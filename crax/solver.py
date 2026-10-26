"""Staggered PF-CZM fracture solver on a structured grid (finite specimens).

:class:`FractureSolver` holds one discretized problem: mesh, material interpolation, density filter and
projection, boundary conditions and the solvers of the staggered scheme. Each load step runs ``sweeps`` staggered
sweeps of

1. the displacement solve ``K(d) u = f`` (Jacobi-preconditioned CG, implicit differentiation),
2. the history update ``H <- max(H, Y(u))`` at the Gauss points, and
3. the damage solve: ``damage_newton_iterations`` projected Newton iterations on ``d_prev <= d <= 1``
   (with the exact adjoint and complementarity polish when ``differentiation="exact-adjoint"``).

The periodic unit cell (:class:`crax.homogenization.PeriodicCellSolver`) subclasses this solver. Methods decorated
with ``jax.jit`` treat the solver instance as static, so build one solver per discretization and reuse it.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import fracture
from .config import Loading, Problem
from .differentiation import clip01, clip_bounds, damage_solve_exact_adjoint, irreversible_max
from .filters import XMIN, cone_kernel, disk_kernel, heaviside_projection, open_average
from .linalg import assembled_diagonal, cg_solve, jacobi_preconditioner, make_matvec
from .mesh import DTYPE, GAUSS_WEIGHTS, N_AT_GP, build_mesh, element_quadrature, gauss_value


def trapz_from_zero(y, x):
    """Trapezoidal integral of ``y(x)`` starting from the origin ``(0, 0)``."""
    y0 = jnp.concatenate([jnp.zeros_like(y[:1]), y])
    x0 = jnp.concatenate([jnp.zeros_like(x[:1]), x])
    return jnp.sum(0.5 * (y0[1:] + y0[:-1]) * (x0[1:] - x0[:-1]))


class FractureSolver:
    """Fracture solver on an open ``nelx x nely`` grid; boundary conditions come from :mod:`crax.specimens`."""

    periodic = False

    def __init__(self, problem: Problem, loading: Loading):
        self.problem = problem
        self.loading = loading
        material = problem.material
        self.nelx, self.nely = int(problem.nelx), int(problem.shape[0])
        self.ne = self.nelx * self.nely
        self.rmin = float(problem.filter_radius)
        self.E0, self.nu, self.Gc0 = float(material.E), float(material.nu), float(material.Gc)
        self.Emin = self.E0 * float(material.E_min_ratio)
        self.Gcmin = self.Gc0 * float(material.Gc_min_ratio)
        self.strength0 = float(material.ft)
        self.strength_min = self.strength0 * float(material.ft_min_ratio)
        self.penal_E = self.penal_Gc = self.penal_strength = float(material.simp_exponent)
        self.kres = float(problem.residual_stiffness)
        self.steps, self.max_uy, self.stagger_iters = int(loading.steps), float(loading.amplitude), int(loading.sweeps)
        self.xmin = XMIN
        self.l = float(problem.phase_field_length)
        self.eta_intermediate = float(problem.projection_threshold)
        self.pfczm_damage_newton_iters = int(problem.damage_newton_iterations)
        self.damage_ste_tau = float(problem.ste_temperature)
        self.exact_adjoint = problem.differentiation == "exact-adjoint"
        # straight-through smooths the backward pass of every damage primitive; the exact adjoint uses hard ones
        self.primitive_mode = "hard" if self.exact_adjoint else "straight-through"
        self.adjoint_polish_sweeps = int(problem.adjoint_polish_sweeps)
        self.remat_load_steps = bool(problem.remat_load_steps)
        self.cg_maxiter = int(problem.cg_maxiter)
        self.linear_solve_ad_mode = "implicit"

        self.width = float(problem.width)
        self.h = self.width / self.nelx
        self.height = self.h * self.nely
        self.psi_full_unit = fracture.make_unit_elastic_energy(self.nu)
        self._build_discretization()

        self.filter_kernel = cone_kernel(self.rmin)
        self.local_volume_radius = float(problem.local_volume_radius)
        self.local_volume_kernel = disk_kernel(self.local_volume_radius)

        self.H0 = jnp.zeros((self.ne, 4), dtype=DTYPE)
        self.U0 = jnp.zeros(self.ndof, dtype=DTYPE)
        # no prescribed crack until a specimen sets one
        self.d_fixed = jnp.array([], dtype=jnp.int32)
        self.d_free = jnp.arange(self.nnode, dtype=jnp.int32)
        self.d0 = jnp.zeros(self.nnode, dtype=DTYPE)

    # ------------------------------------------------------------------------------------------------ setup
    def _build_discretization(self):
        self.coords, self.conn, self.edof = build_mesh(self.nelx, self.nely, self.h)
        self.nnode = (self.nelx + 1) * (self.nely + 1)
        self.ndof = 2 * self.nnode
        self.detJ, self.gradN = jax.vmap(element_quadrature)(self.coords[self.conn])
        # build_mesh gives identical rectangles, so the four per-Gauss-point 8x8 unit stiffness blocks are
        # precomputed once and element stiffness assembly is a weighted sum (the guard keeps the general path)
        detJ_scale = jnp.maximum(jnp.max(jnp.abs(self.detJ)), 1e-30)
        gradN_scale = jnp.maximum(jnp.max(jnp.abs(self.gradN)), 1e-30)
        self.uniform_mesh = bool(
            (jnp.max(jnp.abs(self.detJ - self.detJ[0])) <= 1e-12 * detJ_scale)
            & (jnp.max(jnp.abs(self.gradN - self.gradN[0])) <= 1e-12 * gradN_scale)
        )
        self.unit_gp_stiffness = self._build_unit_gp_stiffness() if self.uniform_mesh else None

    def _build_unit_gp_stiffness(self):
        """Per-Gauss-point 8x8 element stiffness at unit modulus (Hessian of the quadratic energy at zero)."""
        detJ = self.detJ[0]
        gradN = self.gradN[0]

        def gp_hessian(q):
            def gp_energy(u_e):
                return self.psi_full_unit(u_e.T @ gradN[q]) * detJ[q] * GAUSS_WEIGHTS[q]

            return jax.hessian(gp_energy)(jnp.zeros((4, 2), dtype=DTYPE)).reshape(8, 8)

        return jax.vmap(gp_hessian)(jnp.arange(4))

    def set_displacement_bcs(self, support_dofs, load_dofs, load_factors=None):
        """Fix ``support_dofs`` at zero and drive ``load_dofs`` with ``amplitude * load_factors``."""
        support_dofs = jnp.asarray(support_dofs, dtype=jnp.int32).ravel()
        load_dofs = jnp.asarray(load_dofs, dtype=jnp.int32).ravel()
        if load_dofs.size == 0:
            raise ValueError("a specimen must prescribe at least one load dof")
        if load_factors is None:
            load_factors = jnp.ones(load_dofs.shape, dtype=DTYPE)
        else:
            load_factors = jnp.asarray(load_factors, dtype=DTYPE).ravel()
            if load_factors.size == 1:
                load_factors = jnp.full(load_dofs.shape, load_factors[0], dtype=DTYPE)
        if load_factors.shape[0] != load_dofs.shape[0]:
            raise ValueError("load_factors must be scalar or match load_dofs")
        fixed_u = jnp.unique(jnp.concatenate([support_dofs, load_dofs]))
        fixed_mask = jnp.zeros(self.ndof, dtype=bool).at[fixed_u].set(True)
        self.fixed_u = fixed_u
        self.free_u = jnp.arange(self.ndof, dtype=jnp.int32)[~fixed_mask]
        self.load_dofs = load_dofs
        self.load_factors = load_factors

    def set_fixed_damage_nodes(self, damage_nodes):
        """Seed a crack: nodes held at ``d = 1``."""
        damage_nodes = jnp.unique(jnp.asarray(damage_nodes, dtype=jnp.int32).ravel())
        d_mask = jnp.zeros(self.nnode, dtype=bool).at[damage_nodes].set(True)
        self.d_fixed = damage_nodes
        self.d_free = jnp.arange(self.nnode, dtype=jnp.int32)[~d_mask]
        self.d0 = jnp.zeros(self.nnode, dtype=DTYPE).at[damage_nodes].set(1.0)

    def false_design_mask(self):
        return jnp.zeros((self.nely, self.nelx), dtype=bool)

    def element_centers_grid(self):
        """Element centers as a ``(nely, nelx, 2)`` grid."""
        centers = jnp.mean(self.coords[self.conn], axis=1)
        return centers.reshape(self.nelx, self.nely, 2).transpose(1, 0, 2)

    # ------------------------------------------------------------------------------- design -> material
    @partial(jax.jit, static_argnums=0)
    def apply_masks(self, x, solid_mask, void_mask):
        x = jnp.where(solid_mask, 1.0, x)
        x = jnp.where(void_mask, self.xmin, x)
        return jnp.clip(x, self.xmin, 1.0)

    @partial(jax.jit, static_argnums=0, static_argnames=("volfrac",))
    def project_design(self, x, solid_mask, void_mask, volfrac=0.35):
        """Shift the design variables so their mean over active elements meets ``volfrac`` (initial designs)."""
        active_mask = ~(solid_mask | void_mask)
        active_count = jnp.maximum(jnp.sum(active_mask), 1)
        fixed_volume = jnp.sum(solid_mask.astype(DTYPE)) + self.xmin * jnp.sum(void_mask.astype(DTYPE))
        target_active_mean = (volfrac * self.ne - fixed_volume) / active_count
        target_active_mean = jnp.clip(target_active_mean, self.xmin, 1.0)

        lo = jnp.min(x - 1.0) - 1.0
        hi = jnp.max(x - self.xmin) + 1.0

        def body(_, bounds):
            lo, hi = bounds
            theta = 0.5 * (lo + hi)
            xp = jnp.clip(x - theta, self.xmin, 1.0)
            active_mean = jnp.sum(jnp.where(active_mask, xp, 0.0)) / active_count
            too_dense = active_mean > target_active_mean
            return jnp.where(too_dense, theta, lo), jnp.where(too_dense, hi, theta)

        lo, hi = jax.lax.fori_loop(0, 60, body, (lo, hi))
        x_projected = jnp.clip(x - 0.5 * (lo + hi), self.xmin, 1.0)
        x_projected = jnp.where(active_mask, x_projected, x)
        return self.apply_masks(x_projected, solid_mask, void_mask)

    def initial_design(self, volfrac=0.35, solid_mask=None, void_mask=None, dip_amplitude=0.0):
        """Uniform design at ``volfrac`` (finite specimens have no symmetry-breaking dip)."""
        x = volfrac * jnp.ones((self.nely, self.nelx), dtype=DTYPE)
        solid_mask = self.false_design_mask() if solid_mask is None else solid_mask
        void_mask = self.false_design_mask() if void_mask is None else void_mask
        return self.project_design(x, solid_mask, void_mask, volfrac=float(volfrac))

    @partial(jax.jit, static_argnums=0)
    def density_filter(self, x):
        """Filtered density ``F x`` of design variables clipped to ``[xmin, 1]``."""
        return open_average(jnp.clip(x, self.xmin, 1.0), self.filter_kernel)

    @partial(jax.jit, static_argnums=0)
    def linear_filter_field(self, field):
        """The filter applied to an arbitrary element field (sensitivity filter)."""
        return open_average(field, self.filter_kernel)

    @partial(jax.jit, static_argnums=0)
    def local_volume_average(self, rho):
        """Moving average of density over the local-volume disk."""
        return open_average(rho, self.local_volume_kernel)

    @partial(jax.jit, static_argnums=0)
    def physical_density(self, x, beta=1.0, eta=0.5):
        """Physical density ``rho_hat = P_beta,eta(F x)``."""
        rho_bar = self.density_filter(x)
        return heaviside_projection(rho_bar, beta=beta, eta=eta)

    @partial(jax.jit, static_argnums=0)
    def physical_volume(self, x, beta=1.0, eta=0.5):
        return jnp.mean(self.physical_density(x, beta=beta, eta=eta))

    @partial(jax.jit, static_argnums=0)
    def physical_volume_gradient(self, x, beta=1.0, eta=0.5):
        return jax.grad(lambda z: self.physical_volume(z, beta=beta, eta=eta))(x)

    @partial(jax.jit, static_argnums=0, static_argnames=("volfrac",))
    def project_physical_volume(self, x, solid_mask, void_mask, beta=1.0, eta=0.5, volfrac=0.35):
        """Exact shift projection: ``x - theta`` on active elements such that the physical volume is ``volfrac``."""
        active_mask = ~(solid_mask | void_mask)
        x = self.apply_masks(x, solid_mask, void_mask)

        def shifted_volume(theta):
            x_shifted = jnp.where(active_mask, x - theta, x)
            x_shifted = self.apply_masks(x_shifted, solid_mask, void_mask)
            return self.physical_volume(x_shifted, beta=beta, eta=eta), x_shifted

        lo = jnp.asarray(-2.0, dtype=DTYPE)
        hi = jnp.asarray(2.0, dtype=DTYPE)

        def body(_, bounds):
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            volume_mid, _ = shifted_volume(mid)
            too_dense = volume_mid > volfrac
            return jnp.where(too_dense, mid, lo), jnp.where(too_dense, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 80, body, (lo, hi))
        _, x_projected = shifted_volume(0.5 * (lo + hi))
        return x_projected

    def interpolate_material(self, rho_e):
        """SIMP fields ``(E_e, G_e, f_e)`` of element-order physical densities (NumPy or JAX arrays)."""
        Ee = self.Emin + (self.E0 - self.Emin) * rho_e ** self.penal_E
        Gce = self.Gcmin + (self.Gc0 - self.Gcmin) * rho_e ** self.penal_Gc
        strength_e = self.strength_min + (self.strength0 - self.strength_min) * rho_e ** self.penal_strength
        return Ee, Gce, strength_e

    def material_fields(self, x, beta=1.0, eta=0.5):
        """Physical density grid and element fields ``(rho, E_e, G_e, f_e)`` of design variables ``x``."""
        rho = self.physical_density(x, beta=beta, eta=eta)
        rho_e = rho.T.ravel()
        Ee = self.Emin + (self.E0 - self.Emin) * rho_e**self.penal_E
        Gce = self.Gcmin + (self.Gc0 - self.Gcmin) * rho_e**self.penal_Gc
        strength_min = self.strength_min
        strength_e = strength_min + (self.strength0 - strength_min) * rho_e**self.penal_strength
        return rho, Ee, Gce, strength_e

    # ------------------------------------------------------------------------------------------ physics
    def degradation(self, d, E_e, Gc_e, strength_e):
        return fracture.degradation(d, E_e, Gc_e, strength_e, self.l)

    def drive(self, grad_u, E_e):
        return fracture.rankine_drive(grad_u, E_e, self.nu, self.damage_ste_tau, self.primitive_mode)

    def u_stiffness(self, d_nodal, Ee, Gce, strength_e):
        """Element stiffness matrices ``(ne, 8, 8)`` at damage ``d_nodal``."""
        de = d_nodal[self.conn]
        if self.uniform_mesh:
            dq = de @ N_AT_GP.T
            degradation = self.degradation(dq, Ee[:, None], Gce[:, None], strength_e[:, None]) + self.kres
            return jnp.einsum("eq,qij->eij", degradation * Ee[:, None], self.unit_gp_stiffness)

        def elem_K(detJ, gradN, d_e, E_e, Gc_e, ft_e):
            def energy(u_e):
                def per(q):
                    dq = gauss_value(q, d_e)
                    degradation = self.degradation(dq, E_e, Gc_e, ft_e) + self.kres
                    return degradation * E_e * self.psi_full_unit(u_e.T @ gradN[q]) * detJ[q] * GAUSS_WEIGHTS[q]
                return jnp.sum(jax.vmap(per)(jnp.arange(4)))
            return jax.hessian(energy)(jnp.zeros((4, 2), dtype=DTYPE)).reshape(8, 8)

        return jax.vmap(elem_K)(self.detJ, self.gradN, de, Ee, Gce, strength_e)

    @partial(jax.jit, static_argnums=0)
    def u_solve(self, d_nodal, Ee, Gce, strength_e, u_fixed_vals):
        """Displacement solve with prescribed values ``u_fixed_vals`` on ``fixed_u``."""
        Ke = self.u_stiffness(d_nodal, Ee, Gce, strength_e)
        Kv = make_matvec(self.edof, self.ndof, Ke)
        diag = assembled_diagonal(self.edof, self.ndof, Ke)
        U = jnp.zeros(self.ndof, dtype=DTYPE).at[self.fixed_u].set(u_fixed_vals)

        def Kf(vf):
            v = jnp.zeros(self.ndof, dtype=DTYPE).at[self.free_u].set(vf)
            return Kv(v)[self.free_u]

        uf = cg_solve(
            Kf,
            -Kv(U)[self.free_u],
            diag[self.free_u],
            tol=1e-8,
            maxiter=self.cg_maxiter,
            preconditioner=jacobi_preconditioner(diag[self.free_u]),
            ad_mode=self.linear_solve_ad_mode,
        )
        return U.at[self.free_u].add(uf)

    @partial(jax.jit, static_argnums=0)
    def update_history(self, U, H_old, Ee):
        Ue = U[self.edof].reshape(-1, 4, 2)

        def elem_H(u_e, gradN, E_e):
            return jax.vmap(lambda q: self.drive(u_e.T @ gradN[q], E_e))(jnp.arange(4))

        return irreversible_max(H_old, jax.vmap(elem_H)(Ue, self.gradN, Ee), self.damage_ste_tau, self.primitive_mode)

    def damage_element_energy(self, detJ, gradN, H_e, Gc_e, ft_e, E_e, d_e):
        """Total PF-CZM damage energy of one element in polynomial form (used by the exact adjoint).

        Identical to the clipped energy minimized by :meth:`d_solve_projected` for ``d`` in [0, 1], where its solution
        lives; differentiating this form keeps the curvature at the bounds the exact polynomial one.
        """
        c_alpha = jnp.asarray(jnp.pi, dtype=DTYPE)
        l = jnp.asarray(self.l, dtype=DTYPE)
        p = jnp.asarray(fracture.PFCZM_P, dtype=DTYPE)

        def per(q):
            dq = gauss_value(q, d_e)
            gd = d_e @ gradN[q]
            numerator = (1.0 - dq) ** p
            l_ch = E_e * Gc_e / jnp.maximum(ft_e * ft_e, 1e-18)
            a1 = 4.0 * l_ch / (jnp.pi * l)
            polynomial = 1.0 + fracture.PFCZM_A2 * dq + fracture.PFCZM_A3 * dq * dq
            degradation = numerator / jnp.maximum(numerator + a1 * dq * polynomial, 1e-18)
            crack = Gc_e / c_alpha * ((2.0 * dq - dq * dq) / l + l * (gd @ gd))
            return (degradation * H_e[q] + crack) * detJ[q] * GAUSS_WEIGHTS[q]

        return jnp.sum(jax.vmap(per)(jnp.arange(4)))

    @partial(jax.jit, static_argnums=0)
    def d_solve_projected(self, H, d_old, Gce, strength_e, Ee):
        """Projected active-set Newton solve of the damage subproblem on ``d_old <= d <= 1``."""
        conn = self.conn
        c_alpha = jnp.asarray(jnp.pi, dtype=DTYPE)
        mode = self.primitive_mode
        tau = self.damage_ste_tau

        def elem(detJ, gradN, H_e, Gc_e, ft_e, E_e, d_e):
            def energy(local_d):
                def per(q):
                    dq = gauss_value(q, local_d)
                    gd = local_d @ gradN[q]
                    crack = Gc_e / c_alpha * (
                        fracture.crack_density(dq) / jnp.asarray(self.l, dtype=DTYPE)
                        + jnp.asarray(self.l, dtype=DTYPE) * (gd @ gd)
                    )
                    elastic_release = self.degradation(dq, E_e, Gc_e, ft_e) * H_e[q]
                    return (elastic_release + crack) * detJ[q] * GAUSS_WEIGHTS[q]
                return jnp.sum(jax.vmap(per)(jnp.arange(4)))

            return jax.grad(energy)(d_e), jax.hessian(energy)(d_e)

        def newton_body(_, d_current):
            d_current = irreversible_max(d_old, d_current, tau, mode).at[self.d_fixed].set(1.0)
            d_e_current = d_current[conn]
            r_e, K_e = jax.vmap(elem)(self.detJ, self.gradN, H, Gce, strength_e, Ee, d_e_current)

            def Kv(v):
                return jnp.zeros(self.nnode, dtype=DTYPE).at[conn].add(jnp.einsum("eij,ej->ei", K_e, v[conn]))

            residual = jnp.zeros(self.nnode, dtype=DTYPE).at[conn].add(r_e)
            diag = jnp.zeros(self.nnode, dtype=DTYPE).at[conn].add(jax.vmap(jnp.diag)(K_e))
            reg = 1e-10 + 1e-8 * jnp.mean(jnp.abs(diag[self.d_free]))
            lower_bound = d_old
            active = ((d_current - lower_bound) > 1e-10) | (residual < -1e-12)
            active = active.at[self.d_fixed].set(False)
            active_free = active[self.d_free]

            def Kf(vf):
                masked_vf = jnp.where(active_free, vf, 0.0)
                v = jnp.zeros(self.nnode, dtype=DTYPE).at[self.d_free].set(masked_vf)
                active_value = Kv(v)[self.d_free] + reg * vf
                return jnp.where(active_free, active_value, vf)

            rhs = jnp.where(active_free, -residual[self.d_free], 0.0)
            diag_free = jnp.where(active_free, diag[self.d_free] + reg, 1.0)
            diag_full = jnp.zeros(self.nnode, dtype=DTYPE).at[self.d_free].set(diag_free).at[self.d_fixed].set(1.0)
            delta = cg_solve(
                Kf,
                rhs,
                diag_free,
                tol=1e-8,
                maxiter=self.cg_maxiter,
                preconditioner=jacobi_preconditioner(diag_full[self.d_free]),
                ad_mode=self.linear_solve_ad_mode,
            )
            delta = jnp.where(active_free, delta, 0.0)
            trial = d_current.at[self.d_free].add(delta)
            trial = clip_bounds(trial, d_old, 1.0, tau, mode)
            return trial.at[self.d_fixed].set(1.0)

        d0 = irreversible_max(d_old, self.d0, tau, mode).at[self.d_fixed].set(1.0)
        return jax.lax.fori_loop(0, max(int(self.pfczm_damage_newton_iters), 1), newton_body, d0)

    def d_solve(self, H, d_old, Gce, strength_e, Ee):
        """Damage solve of one staggered sweep (projected; plus polish and exact adjoint if configured)."""
        if self.exact_adjoint:
            return damage_solve_exact_adjoint(self, H, d_old, Gce, strength_e, Ee)
        return self.d_solve_projected(H, d_old, Gce, strength_e, Ee)

    @partial(jax.jit, static_argnums=0)
    def reaction(self, U, d_nodal, Ee, Gce, strength_e):
        """Load-weighted sum of the reaction forces on the loaded dofs."""
        Ke = self.u_stiffness(d_nodal, Ee, Gce, strength_e)
        F = jnp.zeros(self.ndof, dtype=DTYPE).at[self.edof].add(jnp.einsum("eij,ej->ei", Ke, U[self.edof]))
        return jnp.sum(F[self.load_dofs] * self.load_factors)

    @partial(jax.jit, static_argnums=0)
    def fracture_energy(self, d_nodal, Gce):
        """Dissipated crack energy ``sum G_e / c_alpha (alpha(d) / l + l |grad d|^2)``."""
        de = d_nodal[self.conn]
        c_alpha = jnp.asarray(jnp.pi, dtype=DTYPE)

        def elem_energy(detJ, gradN, d_e, Gc_e):
            def per(q):
                dq = gauss_value(q, d_e)
                gd = d_e @ gradN[q]
                return Gc_e / c_alpha * (
                    fracture.crack_density(dq) / jnp.asarray(self.l, dtype=DTYPE)
                    + jnp.asarray(self.l, dtype=DTYPE) * (gd @ gd)
                ) * detJ[q] * GAUSS_WEIGHTS[q]
            return jnp.sum(jax.vmap(per)(jnp.arange(4)))

        return jnp.sum(jax.vmap(elem_energy)(self.detJ, self.gradN, de, Gce))

    def _element_state(self, grad_u, d_e, q, E_e, Gc_e, ft_e, H_e):
        sigma_unit = fracture.effective_stress_unit(grad_u, self.nu)
        damage_gp = gauss_value(q, d_e)
        degradation = self.degradation(damage_gp, E_e, Gc_e, ft_e) + self.kres
        sigma = degradation * E_e * sigma_unit
        sxx, syy, sxy = sigma[0, 0], sigma[1, 1], sigma[0, 1]
        von_mises = jnp.sqrt(jnp.maximum(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, 0.0))
        tensile_energy = self.drive(grad_u, E_e)
        return von_mises, tensile_energy, H_e[q], damage_gp

    @partial(jax.jit, static_argnums=0)
    def state_fields(self, U, d_nodal, Ee, Gce, strength_e, H):
        """Element means of von Mises stress, current drive, history and damage."""
        Ue = U[self.edof].reshape(-1, 4, 2)
        de = d_nodal[self.conn]

        def elem_fields(u_e, d_e, gradN, E_e, Gc_e, ft_e, H_e):
            def per(q):
                return self._element_state(u_e.T @ gradN[q], d_e, q, E_e, Gc_e, ft_e, H_e)

            vm, te, drive, dg = jax.vmap(per)(jnp.arange(4))
            return jnp.mean(vm), jnp.mean(te), jnp.mean(drive), jnp.mean(dg)

        return jax.vmap(elem_fields)(Ue, de, self.gradN, Ee, Gce, strength_e, H)

    @partial(jax.jit, static_argnums=0)
    def pre_damage_stiffness(self, x, beta=1.0, eta=0.5):
        """Secant stiffness ``|R| / u`` of the undamaged specimen at the first load increment."""
        _, Ee, Gce, strength_e = self.material_fields(x, beta=beta, eta=eta)
        uy = jnp.maximum(jnp.asarray(abs(self.max_uy) / max(int(self.steps), 1), dtype=DTYPE), 1e-12)
        prescribed = jnp.zeros(self.ndof, dtype=DTYPE).at[self.load_dofs].set(uy * self.load_factors)
        U = self.u_solve(self.d0, Ee, Gce, strength_e, prescribed[self.fixed_u])
        return jnp.abs(self.reaction(U, self.d0, Ee, Gce, strength_e)) / uy

    # ------------------------------------------------------------------------------------- load history
    def _weighted_damage_series(self, rho, element_damage_history):
        rho_e = rho.T.ravel()
        density_mass = jnp.maximum(jnp.sum(rho_e), 1e-12)
        density_weighted = jnp.sum(element_damage_history * rho_e[None, :], axis=1) / density_mass
        material_weight = clip01(rho_e, self.damage_ste_tau, self.primitive_mode) ** jnp.asarray(
            max(float(self.penal_Gc), 1.0), dtype=DTYPE)
        material_mass = jnp.maximum(jnp.sum(material_weight), 1e-12)
        material_weighted = jnp.sum(element_damage_history * material_weight[None, :], axis=1) / material_mass
        return density_weighted, material_weighted

    def _scan_load_steps(self, step, n_steps):
        step_fn = jax.checkpoint(step) if self.remat_load_steps else step
        load_indices = jnp.arange(1, n_steps + 1, dtype=DTYPE)
        return jax.lax.scan(step_fn, (self.U0, self.H0, self.d0), load_indices)

    def _staggered_step(self, Ee, Gce, strength_e, load_index):
        uy = self.max_uy * load_index / self.steps
        prescribed = jnp.zeros(self.ndof, dtype=DTYPE).at[self.load_dofs].set(uy * self.load_factors)
        u_fixed_vals = prescribed[self.fixed_u]

        def sweep(_, inner):
            U, H, d = inner
            U = self.u_solve(d, Ee, Gce, strength_e, u_fixed_vals)
            H = self.update_history(U, H, Ee)
            d = self.d_solve(H, d, Gce, strength_e, Ee)
            return U, H, d

        return uy, sweep

    @partial(jax.jit, static_argnums=0)
    def forward_sample(self, x, strength_multiplier, toughness_multiplier, beta=1.0, eta=0.5):
        """Full load history of design variables ``x`` on one realization (filter and projection at ``beta``)."""
        rho, Ee, Gce_base, strength_base = self.material_fields(x, beta=beta, eta=eta)
        Gce = Gce_base * toughness_multiplier
        strength_e = strength_base * strength_multiplier

        def step(carry, load_index):
            uy, sweep = self._staggered_step(Ee, Gce, strength_e, load_index)
            U, H, d = jax.lax.fori_loop(0, self.stagger_iters, sweep, carry)
            R = self.reaction(U, d, Ee, Gce, strength_e)
            G = self.fracture_energy(d, Gce)
            vm, te, drive, element_damage = self.state_fields(U, d, Ee, Gce, strength_e, H)
            return (U, H, d), (uy, R, G, jnp.max(d), jnp.mean(d), d, vm, te, drive, element_damage)

        (U, H, d), hist = self._scan_load_steps(step, self.steps)
        (displacements, reactions, fracture_energies, max_damage, mean_damage,
         damage_history, von_mises_history, tensile_energy_history, drive_history, element_damage_history) = hist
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
            "damage_history": damage_history,
            "von_mises_history": von_mises_history,
            "tensile_energy_history": tensile_energy_history,
            "drive_history": drive_history,
            "element_damage_history": element_damage_history,
            "final_damage": d,
            "final_displacement": U,
            "final_history": H,
        }

    def forward_sample_with_u_history(self, x, strength_multiplier, toughness_multiplier, beta=1.0, eta=0.5):
        """:meth:`forward_sample` that also stores the nodal displacement of every load step (movies)."""
        rho, Ee, Gce_base, strength_base = self.material_fields(x, beta=beta, eta=eta)
        Gce = Gce_base * toughness_multiplier
        strength_e = strength_base * strength_multiplier

        def step(carry, load_index):
            uy, sweep = self._staggered_step(Ee, Gce, strength_e, load_index)
            U, H, d = jax.lax.fori_loop(0, self.stagger_iters, sweep, carry)
            R = self.reaction(U, d, Ee, Gce, strength_e)
            vm, te, drive, element_damage = self.state_fields(U, d, Ee, Gce, strength_e, H)
            return (U, H, d), (uy, R, d, U, vm, te, drive, element_damage)

        (U, H, d), hist = self._scan_load_steps(step, self.steps)
        (displacements, reactions, damage_history, displacement_history,
         von_mises_history, tensile_energy_history, drive_history, element_damage_history) = hist
        density_weighted, material_weighted = self._weighted_damage_series(rho, element_damage_history)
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
            "damage_history": damage_history,
            "displacement_history": displacement_history,
            "von_mises_history": von_mises_history,
            "tensile_energy_history": tensile_energy_history,
            "drive_history": drive_history,
            "element_damage_history": element_damage_history,
            "final_damage": d,
            "final_displacement": U,
            "final_history": H,
        }

    def forward_from_density(self, rho_physical, strength_multiplier, toughness_multiplier):
        """Load history of a physical density grid (no filter or projection; refined-mesh evaluation).

        Returns ``(displacements, reactions, max_damage, final_damage)``.
        """
        rho_e = jnp.asarray(rho_physical, dtype=DTYPE).T.ravel()
        Ee = self.Emin + (self.E0 - self.Emin) * rho_e ** self.penal_E
        Gce = (self.Gcmin + (self.Gc0 - self.Gcmin) * rho_e ** self.penal_Gc) * toughness_multiplier
        strength_e = (self.strength_min
                      + (self.strength0 - self.strength_min) * rho_e ** self.penal_strength) * strength_multiplier
        return self.history_from_fields(Ee, Gce, strength_e)

    def history_from_fields(self, Ee, Gce, strength_e):
        """Load history of element fields ``(E_e, G_e, f_e)``; differentiable in all three (inverse identification).

        Returns ``(amplitudes, reactions, max_damage, final_damage)``.
        """
        def step(carry, load_index):
            uy, sweep = self._staggered_step(Ee, Gce, strength_e, load_index)
            U, H, d = jax.lax.fori_loop(0, self.stagger_iters, sweep, carry)
            R = self.reaction(U, d, Ee, Gce, strength_e)
            return (U, H, d), (uy, R, jnp.max(d))

        load_indices = jnp.arange(1, self.steps + 1, dtype=DTYPE)
        (U, H, d), (displacements, reactions, max_damage) = jax.lax.scan(
            step, (self.U0, self.H0, self.d0), load_indices)
        return displacements, reactions, max_damage, d
