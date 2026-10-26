"""Periodic unit cell under macroscopic strain: first-order computational homogenization.

The displacement is split into an affine part and a periodic fluctuation, ``u(X) = e eps_hat X + u_tilde(X)``
(SI Section S1). Periodicity is structural: the mesh wraps around the cell (a torus), so the fluctuation and the
damage field are periodic by construction and cracks connect across the cell boundary; the staggered solver, the
damage adjoint and the optimizer run unchanged. The affine part enters through the consistent load
``f = sum_e K_e(d) u_aff_e``, exact because bilinear elements reproduce affine fields, and ``K(d) u_tilde = -f``.
Only the two rigid translations are zero modes; node 0 is pinned.

Loading is strain controlled (a softening cell has no equilibrium past its peak under stress control): the amplitude
``e`` of the load direction ``eps_hat`` (Voigt ``(exx, eyy, gxy)``) is ramped like every other load program. The
reaction ``R = dPsi/de = |Omega| sigma_bar : eps_hat`` is the work conjugate of the amplitude (Hill-Mandel), so the
absorbed work, peak stress and stiffness are homogenized cell properties. ``nelx x nely`` cells of width ``width``
model ``n x m`` supercells with the element size unchanged.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .config import Loading, Problem, load_direction
from .differentiation import irreversible_max
from .filters import periodic_average
from .linalg import assembled_diagonal, cg_solve, jacobi_preconditioner, make_matvec
from .mesh import DTYPE, GAUSS_WEIGHTS, build_periodic_mesh, element_quadrature, gauss_value
from .solver import FractureSolver, trapz_from_zero


def macro_strain_tensor(voigt):
    """Symmetric 2x2 strain tensor of a Voigt vector ``(exx, eyy, gxy)`` (engineering shear)."""
    return jnp.array(
        [[voigt[0], 0.5 * voigt[2]], [0.5 * voigt[2], voigt[1]]],
        dtype=DTYPE,
    )


class PeriodicCellSolver(FractureSolver):
    """Fracture-aware homogenization of a periodic cell (or an ``n x m`` periodic supercell).

    The macroscopic strain direction is ``loading.direction``; the per-call argument ``macro_voigt`` of the
    solves overrides it (random-direction optimization). Nodal outputs of the load history are mapped back to the
    ``(nelx+1) x (nely+1)`` plotting layout, and the affine part is added back to displacements.
    """

    periodic = True

    def __init__(self, problem: Problem, loading: Loading):
        super().__init__(problem, loading)
        self.macro_strain_voigt = jnp.asarray(load_direction(loading.direction), dtype=DTYPE)
        self.macro_strain_mat = macro_strain_tensor(self.macro_strain_voigt)
        h = self.h
        x_ref = jnp.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]], dtype=DTYPE)
        # nodal values of eps_hat . x on the reference element, per unit amplitude
        self.affine_element_dofs = (x_ref @ self.macro_strain_mat.T).reshape(-1)

        # gauge: rigid translations are the only zero modes of the periodic fluctuation; pin node 0
        self.fixed_u = jnp.array([0, 1], dtype=jnp.int32)
        fixed_mask = jnp.zeros(self.ndof, dtype=bool).at[self.fixed_u].set(True)
        self.free_u = jnp.arange(self.ndof, dtype=jnp.int32)[~fixed_mask]

        # gather maps from the standard (nelx+1) x (nely+1) layout (node id (nely+1) ix + iy) to torus nodes, and
        # the affine field at the standard node coordinates per unit amplitude
        nelx, nely = self.nelx, self.nely
        ix = np.repeat(np.arange(nelx + 1), nely + 1)
        iy = np.tile(np.arange(nely + 1), nelx + 1)
        torus_node = nely * (ix % nelx) + (iy % nely)
        self.std_node_map = jnp.asarray(torus_node, dtype=jnp.int32)
        std_dofs = np.stack([2 * torus_node, 2 * torus_node + 1], axis=1).reshape(-1)
        self.std_dof_map = jnp.asarray(std_dofs, dtype=jnp.int32)
        coords_std = np.stack([ix, iy], axis=1).astype(np.float64) * h
        affine_std = coords_std @ np.asarray(self.macro_strain_mat).T
        self.std_affine_dofs = jnp.asarray(affine_std.reshape(-1), dtype=DTYPE)

    def _build_discretization(self):
        # every element is the same h x h square, so element geometry comes from one reference element
        nelx, nely, h = self.nelx, self.nely, self.h
        self.conn, self.edof = build_periodic_mesh(nelx, nely)
        self.nnode = nelx * nely
        self.ndof = 2 * self.nnode
        x_ref = jnp.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]], dtype=DTYPE)
        detJ_ref, gradN_ref = element_quadrature(x_ref)
        self.detJ = jnp.tile(detJ_ref[None, :], (self.ne, 1))
        self.gradN = jnp.tile(gradN_ref[None, ...], (self.ne, 1, 1, 1))
        self.uniform_mesh = True
        self.unit_gp_stiffness = self._build_unit_gp_stiffness()

    def element_centers_grid(self):
        xs = (jnp.arange(self.nelx, dtype=DTYPE) + 0.5) * self.h
        ys = (jnp.arange(self.nely, dtype=DTYPE) + 0.5) * self.h
        gx, gy = jnp.meshgrid(xs, ys, indexing="xy")
        return jnp.stack([gx, gy], axis=-1)

    def _macro_dirs(self, macro_voigt):
        """(voigt, strain matrix, affine element dofs) of a load direction; None = the configured direction."""
        if macro_voigt is None:
            return self.macro_strain_voigt, self.macro_strain_mat, self.affine_element_dofs
        voigt = jnp.asarray(macro_voigt, dtype=DTYPE)
        mat = macro_strain_tensor(voigt)
        h = self.h
        x_ref = jnp.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]], dtype=DTYPE)
        return voigt, mat, (x_ref @ mat.T).reshape(-1)

    # ------------------------------------------------------------------------- periodic filters
    @partial(jax.jit, static_argnums=0)
    def density_filter(self, x):
        # a tileable cell needs a periodic filter, or the boundary rings bias the design
        return periodic_average(jnp.clip(x, self.xmin, 1.0), self.filter_kernel)

    @partial(jax.jit, static_argnums=0)
    def linear_filter_field(self, field):
        return periodic_average(field, self.filter_kernel)

    @partial(jax.jit, static_argnums=0)
    def local_volume_average(self, rho):
        return periodic_average(rho, self.local_volume_kernel)

    def initial_design(self, volfrac=0.35, solid_mask=None, void_mask=None, dip_amplitude=0.5):
        """Uniform density with a centered Gaussian dip (depth ``dip_amplitude * volfrac``, width ``0.15 L``).

        A uniform cell under uniform macroscopic strain has uniform gradients and nothing nucleates; the dip breaks
        the symmetry (random fields also do, but the dip makes deterministic runs reproducible).
        """
        x = volfrac * jnp.ones((self.nely, self.nelx), dtype=DTYPE)
        centers = self.element_centers_grid()
        radius = 0.15 * min(self.width, self.height)
        r2 = (centers[..., 0] - 0.5 * self.width) ** 2 + (centers[..., 1] - 0.5 * self.height) ** 2
        seed = dip_amplitude * volfrac * jnp.exp(-0.5 * r2 / max(radius**2, 1e-12))
        x = jnp.clip(x - seed, self.xmin, 1.0)
        solid_mask = self.false_design_mask() if solid_mask is None else solid_mask
        void_mask = self.false_design_mask() if void_mask is None else void_mask
        return self.project_design(x, solid_mask, void_mask, volfrac=float(volfrac))

    # ----------------------------------------------------------------------------- cell physics
    @partial(jax.jit, static_argnums=0)
    def u_solve_cell(self, d_nodal, Ee, Gce, strength_e, strain_amplitude, macro_voigt=None):
        """Periodic fluctuation under macroscopic strain ``strain_amplitude * eps_hat``.

        The consistent load is ``f = sum_e K_e u_aff_e`` (exactly ``int B^T C(d) eps_bar`` per element); for a
        homogeneous cell it vanishes identically and the fluctuation is zero.
        """
        _, _, affine_dofs = self._macro_dirs(macro_voigt)
        Ke = self.u_stiffness(d_nodal, Ee, Gce, strength_e)
        Kv = make_matvec(self.edof, self.ndof, Ke)
        diag = assembled_diagonal(self.edof, self.ndof, Ke)
        u_affine = strain_amplitude * affine_dofs
        macro_force = jnp.zeros(self.ndof, dtype=DTYPE).at[self.edof].add(
            jnp.einsum("eij,j->ei", Ke, u_affine)
        )

        def Kf(vf):
            v = jnp.zeros(self.ndof, dtype=DTYPE).at[self.free_u].set(vf)
            return Kv(v)[self.free_u]

        uf = cg_solve(
            Kf,
            (-macro_force)[self.free_u],
            diag[self.free_u],
            tol=1e-8,
            maxiter=self.cg_maxiter,
            preconditioner=jacobi_preconditioner(diag[self.free_u]),
            ad_mode=self.linear_solve_ad_mode,
        )
        return jnp.zeros(self.ndof, dtype=DTYPE).at[self.free_u].set(uf)

    def cell_strain_energy(self, U, d_nodal, Ee, Gce, strength_e, macro_strain_voigt):
        """Degraded elastic energy of the cell at the total strain ``eps_bar + grad u_tilde``."""
        Ue = U[self.edof].reshape(-1, 4, 2)
        de = d_nodal[self.conn]
        eps_mat = macro_strain_tensor(macro_strain_voigt)

        def elem_energy(u_e, d_e, detJ, gradN, E_e, Gc_e, ft_e):
            def per(q):
                dq = gauss_value(q, d_e)
                degradation = self.degradation(dq, E_e, Gc_e, ft_e) + self.kres
                return degradation * E_e * self.psi_full_unit(eps_mat + u_e.T @ gradN[q]) * detJ[q] * GAUSS_WEIGHTS[q]

            return jnp.sum(jax.vmap(per)(jnp.arange(4)))

        return jnp.sum(jax.vmap(elem_energy)(Ue, de, self.detJ, self.gradN, Ee, Gce, strength_e))

    @partial(jax.jit, static_argnums=0)
    def macro_reaction(self, U, d_nodal, Ee, Gce, strength_e, strain_amplitude, macro_voigt=None):
        """``d(cell energy)/d(amplitude)`` at fixed fluctuation ``= |cell| sigma_bar : eps_hat``."""
        voigt, _, _ = self._macro_dirs(macro_voigt)

        def energy_of(amplitude):
            return self.cell_strain_energy(U, d_nodal, Ee, Gce, strength_e, amplitude * voigt)

        return jax.grad(energy_of)(strain_amplitude)

    @partial(jax.jit, static_argnums=0)
    def macro_stress_voigt(self, U, d_nodal, Ee, Gce, strength_e, strain_amplitude):
        """Homogenized stress ``(sxx, syy, sxy)`` from the Hill-Mandel energy derivative."""
        area = self.width * self.height

        def energy_of(voigt):
            return self.cell_strain_energy(U, d_nodal, Ee, Gce, strength_e, voigt)

        base = strain_amplitude * self.macro_strain_voigt
        gradient = jax.grad(energy_of)(base)
        # d/d(gxy) of the energy is |cell| * sxy with engineering shear
        return gradient / area

    @partial(jax.jit, static_argnums=0)
    def update_history_cell(self, U, H_old, Ee, strain_amplitude, macro_voigt=None):
        _, strain_mat, _ = self._macro_dirs(macro_voigt)
        Ue = U[self.edof].reshape(-1, 4, 2)
        eps_mat = strain_amplitude * strain_mat

        def elem_H(u_e, gradN, E_e):
            return jax.vmap(lambda q: self.drive(eps_mat + u_e.T @ gradN[q], E_e))(jnp.arange(4))

        return irreversible_max(H_old, jax.vmap(elem_H)(Ue, self.gradN, Ee), self.damage_ste_tau, self.primitive_mode)

    @partial(jax.jit, static_argnums=0)
    def state_fields_cell(self, U, d_nodal, Ee, Gce, strength_e, H, strain_amplitude, macro_voigt=None):
        """Element means of von Mises stress, current drive, history and damage at the total strain."""
        _, strain_mat, _ = self._macro_dirs(macro_voigt)
        Ue = U[self.edof].reshape(-1, 4, 2)
        de = d_nodal[self.conn]
        eps_mat = strain_amplitude * strain_mat

        def elem_fields(u_e, d_e, gradN, E_e, Gc_e, ft_e, H_e):
            def per(q):
                return self._element_state(eps_mat + u_e.T @ gradN[q], d_e, q, E_e, Gc_e, ft_e, H_e)

            vm, te, drive, dg = jax.vmap(per)(jnp.arange(4))
            return jnp.mean(vm), jnp.mean(te), jnp.mean(drive), jnp.mean(dg)

        return jax.vmap(elem_fields)(Ue, de, self.gradN, Ee, Gce, strength_e, H)

    @partial(jax.jit, static_argnums=0)
    def pre_damage_stiffness(self, x, beta=1.0, eta=0.5, macro_voigt=None):
        """Homogenized modulus ``|cell| sigma_bar : eps_hat / e`` of the undamaged cell at ``e = amplitude / steps``."""
        _, Ee, Gce, strength_e = self.material_fields(x, beta=beta, eta=eta)
        amplitude = jnp.maximum(
            jnp.asarray(abs(self.max_uy) / max(int(self.steps), 1), dtype=DTYPE), 1e-12
        )
        U = self.u_solve_cell(self.d0, Ee, Gce, strength_e, amplitude, macro_voigt=macro_voigt)
        return jnp.abs(self.macro_reaction(U, self.d0, Ee, Gce, strength_e, amplitude,
                                           macro_voigt=macro_voigt)) / amplitude

    # ----------------------------------------------------------------------------- load history
    def _cell_sweep(self, Ee, Gce, strength_e, amplitude, macro_voigt):
        def sweep(_, inner):
            U, H, d = inner
            U = self.u_solve_cell(d, Ee, Gce, strength_e, amplitude, macro_voigt=macro_voigt)
            H = self.update_history_cell(U, H, Ee, amplitude, macro_voigt=macro_voigt)
            d = self.d_solve(H, d, Gce, strength_e, Ee)
            return U, H, d
        return sweep

    @partial(jax.jit, static_argnums=0)
    def forward_sample(self, x, strength_multiplier, toughness_multiplier, beta=1.0, eta=0.5, macro_voigt=None):
        """Full load history of design variables ``x`` on one realization (filter and projection at ``beta``)."""
        rho, Ee, Gce_base, strength_base = self.material_fields(x, beta=beta, eta=eta)
        Gce = Gce_base * toughness_multiplier
        strength_e = strength_base * strength_multiplier

        def step(carry, load_index):
            amplitude = self.max_uy * load_index / self.steps
            sweep = self._cell_sweep(Ee, Gce, strength_e, amplitude, macro_voigt)
            U, H, d = jax.lax.fori_loop(0, self.stagger_iters, sweep, carry)
            R = self.macro_reaction(U, d, Ee, Gce, strength_e, amplitude, macro_voigt=macro_voigt)
            G = self.fracture_energy(d, Gce)
            vm, te, drive, element_damage = self.state_fields_cell(
                U, d, Ee, Gce, strength_e, H, amplitude, macro_voigt=macro_voigt)
            return (U, H, d), (amplitude, R, G, jnp.max(d), jnp.mean(d), d, vm, te, drive, element_damage)

        (U, H, d), hist = self._scan_load_steps(step, self.steps)
        (displacements, reactions, fracture_energies, max_damage, mean_damage,
         damage_history, von_mises_history, tensile_energy_history, drive_history,
         element_damage_history) = hist
        density_weighted, material_weighted = self._weighted_damage_series(rho, element_damage_history)
        return {
            "rho": rho,
            "displacements": displacements,
            "reactions": reactions,
            "absorbed_work": trapz_from_zero(jnp.abs(reactions), displacements),
            "peak_reaction": jnp.max(jnp.abs(reactions)),
            "fracture_energies": fracture_energies,
            "max_damage": max_damage,
            "mean_damage": mean_damage,
            "density_weighted_mean_damage": density_weighted,
            "density_weighted_final_damage": density_weighted[-1],
            "material_weighted_mean_damage": material_weighted,
            "material_weighted_final_damage": material_weighted[-1],
            "damage_history": damage_history[:, self.std_node_map],
            "von_mises_history": von_mises_history,
            "tensile_energy_history": tensile_energy_history,
            "drive_history": drive_history,
            "element_damage_history": element_damage_history,
            "final_damage": d[self.std_node_map],
            "final_displacement": U[self.std_dof_map] + displacements[-1] * self.std_affine_dofs,
            "final_history": H,
        }

    def forward_sample_with_u_history(self, x, strength_multiplier, toughness_multiplier, beta=1.0, eta=0.5):
        """:meth:`forward_sample` that also stores the total displacement of every load step (movies)."""
        rho, Ee, Gce_base, strength_base = self.material_fields(x, beta=beta, eta=eta)
        Gce = Gce_base * toughness_multiplier
        strength_e = strength_base * strength_multiplier

        def step(carry, load_index):
            amplitude = self.max_uy * load_index / self.steps
            sweep = self._cell_sweep(Ee, Gce, strength_e, amplitude, None)
            U, H, d = jax.lax.fori_loop(0, self.stagger_iters, sweep, carry)
            R = self.macro_reaction(U, d, Ee, Gce, strength_e, amplitude)
            vm, te, drive, element_damage = self.state_fields_cell(U, d, Ee, Gce, strength_e, H, amplitude)
            return (U, H, d), (amplitude, R, d, U, vm, te, drive, element_damage)

        (U, H, d), hist = self._scan_load_steps(step, self.steps)
        (displacements, reactions, damage_history, displacement_history,
         von_mises_history, tensile_energy_history, drive_history, element_damage_history) = hist
        density_weighted, material_weighted = self._weighted_damage_series(rho, element_damage_history)
        displacement_history_std = (
            displacement_history[:, self.std_dof_map]
            + displacements[:, None] * self.std_affine_dofs[None, :]
        )
        return {
            "rho": rho,
            "displacements": displacements,
            "reactions": reactions,
            "absorbed_work": trapz_from_zero(jnp.abs(reactions), displacements),
            "peak_reaction": jnp.max(jnp.abs(reactions)),
            "max_damage": jnp.max(damage_history, axis=1),
            "mean_damage": jnp.mean(damage_history, axis=1),
            "density_weighted_mean_damage": density_weighted,
            "material_weighted_mean_damage": material_weighted,
            "damage_history": damage_history[:, self.std_node_map],
            "displacement_history": displacement_history_std,
            "von_mises_history": von_mises_history,
            "tensile_energy_history": tensile_energy_history,
            "drive_history": drive_history,
            "element_damage_history": element_damage_history,
            "final_damage": d[self.std_node_map],
            "final_displacement": U[self.std_dof_map] + displacements[-1] * self.std_affine_dofs,
            "final_history": H,
        }

    def forward_from_density(self, rho_physical, strength_multiplier, toughness_multiplier):
        """Load history of a physical density grid, no filter or projection (the certification forward solve).

        The SIMP fields are formed with the array type of ``rho_physical`` (NumPy for a NumPy grid, exactly as the
        certification runs of the paper). Returns ``(strains, reactions, max_damage, final_damage)``; the final
        damage is a torus nodal vector (``nely * ix + iy``).
        """
        rho_e = rho_physical.T.ravel()
        Ee = self.Emin + (self.E0 - self.Emin) * rho_e ** self.penal_E
        Gce_base = self.Gcmin + (self.Gc0 - self.Gcmin) * rho_e ** self.penal_Gc
        strength_base = self.strength_min + (self.strength0 - self.strength_min) * rho_e ** self.penal_strength
        Gce = Gce_base * toughness_multiplier
        strength_e = strength_base * strength_multiplier
        return self.history_from_fields(Ee, Gce, strength_e)

    def history_from_fields(self, Ee, Gce, strength_e):
        """Load history of element fields ``(E_e, G_e, f_e)``; differentiable in all three (inverse identification).

        Returns ``(strains, reactions, max_damage, final_damage)``.
        """
        steps, stagger_iters, max_uy = self.steps, self.stagger_iters, self.max_uy

        def step(carry, load_index):
            amplitude = max_uy * load_index / steps
            sweep = self._cell_sweep(Ee, Gce, strength_e, amplitude, None)
            U, H, d = jax.lax.fori_loop(0, stagger_iters, sweep, carry)
            R = self.macro_reaction(U, d, Ee, Gce, strength_e, amplitude)
            return (U, H, d), (amplitude, R, jnp.max(d))

        load_indices = jnp.arange(1, steps + 1, dtype=DTYPE)
        (U, H, d), (displacements, reactions, max_damage) = jax.lax.scan(
            step, (self.U0, self.H0, self.d0), load_indices)
        return displacements, reactions, max_damage, d
