"""Fast displacement solve for large structured finite specimens (the 2-million-element compact-tension specimens).

The general solver forms the element stiffness array ``(ne, 8, 8)`` and runs Jacobi-preconditioned CG with
gather/scatter products; on the compact-tension specimens that needs 20-26 thousand iterations per solve. This module
solves the same linear system (same element stiffness from the per-Gauss-point moduli and the unit Gauss-point
stiffness blocks, same free/fixed dofs, same stopping rule ``|r|^2 <= max(tol^2 |b|^2, atol^2)``) with

* a stencil matrix-vector product on the structured grid (no element blocks stored, the scatter is four shifted adds);
* a geometric multigrid V(nu, nu)-cycle preconditioner (mode ``"vcycle"``, used in the paper): factor-2 bilinear
  coarsening down to a coarsest grid of at most about 4500 dofs (dense inverse), Galerkin coarse operators built by
  aggregating element matrices (exact ``P^T A P``, robust to the 1e-9 void contrast), damped-Jacobi smoothing with
  ``omega = (4/3) / lambda_max(D^-1 A)`` from a power iteration; or a two-level Jacobi plus Galerkin coarse correction
  (mode ``"twolevel"``).

CG with any SPD preconditioner converges to the same solution; only the iteration count changes. Node numbering
assumed (checked): node ``(ix, iy) -> (nely + 1) ix + iy``, element ``(ex, ey) -> nely ex + ey``.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .mesh import DTYPE, N_AT_GP
from .solver import trapz_from_zero

_OFF = ((0, 0), (1, 0), (1, 1), (0, 1))  # element-local node offsets (counterclockwise)


def _interp_1d(n_el, c):
    """(n_el + 1) x (n_el / c + 1) linear interpolation from coarse to fine nodes."""
    nc = n_el // c
    P = np.zeros((n_el + 1, nc + 1))
    i = np.arange(n_el + 1)
    I = np.minimum(i // c, nc - 1)
    s = (i - c * I) / c
    P[i, I] += 1.0 - s
    P[i, I + 1] += s
    return P


def _galerkin_blocks(c):
    """W_l (c^2, 8, 8): coarse-element dofs -> dofs of the fine element at local position l = lx * c + ly."""
    W = np.zeros((c * c, 8, 8))
    for lx in range(c):
        for ly in range(c):
            for na, (dx, dy) in enumerate(_OFF):
                x, y = (lx + dx) / c, (ly + dy) / c
                for nA, (DX, DY) in enumerate(_OFF):
                    phi = (x if DX else 1.0 - x) * (y if DY else 1.0 - y)
                    for comp in range(2):
                        W[lx * c + ly, 2 * na + comp, 2 * nA + comp] = phi
    return W


def _shift_add(f, shape):
    """Element-node contributions f[k] (nx, ny, 2) for local nodes k = 0..3 -> nodal (nx+1, ny+1, 2)."""
    out = jnp.zeros(shape, dtype=f[0].dtype)
    return out.at[:-1, :-1].add(f[0]).at[1:, :-1].add(f[1]).at[1:, 1:].add(f[2]).at[:-1, 1:].add(f[3])


def _elem_apply(Ke, V):
    """Explicit element matrices Ke (nx, ny, 8, 8) applied to nodal V (nx+1, ny+1, 2)."""
    ve = jnp.concatenate([V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]], axis=-1)
    fe = jnp.einsum("xyij,xyj->xyi", Ke, ve)
    return _shift_add([fe[..., 2 * k:2 * k + 2] for k in range(4)], V.shape)


def _elem_diag(Ke):
    de = jnp.diagonal(Ke, axis1=-2, axis2=-1)
    nx, ny = Ke.shape[:2]
    return _shift_add([de[..., 2 * k:2 * k + 2] for k in range(4)], (nx + 1, ny + 1, 2))


def _prolong2(C):
    """Factor-2 bilinear interpolation, nodal (n+1, m+1, 2) -> (2n+1, 2m+1, 2)."""
    def along0(A):
        odd = 0.5 * (A[:-1] + A[1:])
        inter = jnp.stack([A[:-1], odd], axis=1).reshape((2 * (A.shape[0] - 1),) + A.shape[1:])
        return jnp.concatenate([inter, A[-1:]], axis=0)
    return jnp.swapaxes(along0(jnp.swapaxes(along0(C), 0, 1)), 0, 1)


def _restrict2(F):
    """Transpose of :func:`_prolong2`."""
    def along0(A):
        even = A[0::2]
        odd = A[1::2]
        return even.at[:-1].add(0.5 * odd).at[1:].add(0.5 * odd)
    return jnp.swapaxes(along0(jnp.swapaxes(along0(F), 0, 1)), 0, 1)


class GridSolver:
    """Stencil CG solver with a multigrid (``"vcycle"``) or two-level (``"twolevel"``) preconditioner."""

    def __init__(self, solver, coarsen=32, mode="vcycle", nu=2, max_coarse_dof=4500):
        nelx, nely, c = int(solver.nelx), int(solver.nely), int(coarsen)
        assert solver.uniform_mesh and solver.unit_gp_stiffness is not None, "uniform structured mesh required"
        assert nelx % c == 0 and nely % c == 0, f"coarsening {c} must divide the grid {nelx} x {nely}"
        conn = np.asarray(solver.conn)
        ex, ey = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        ex, ey = ex.ravel(), ey.ravel()
        a = (nely + 1) * ex + ey
        b = (nely + 1) * (ex + 1) + ey
        assert np.array_equal(conn, np.stack([a, b, b + 1, a + 1], 1)), "unexpected mesh numbering"
        self.nelx, self.nely, self.c = nelx, nely, c
        self.ncx, self.ncy = nelx // c, nely // c
        self.nE = self.ncx * self.ncy
        self.ncdof = 2 * (self.ncx + 1) * (self.ncy + 1)
        self.Kq_np = np.asarray(solver.unit_gp_stiffness, dtype=np.float64)          # (4, 8, 8)
        self.Kq = jnp.asarray(self.Kq_np, dtype=DTYPE)
        free = np.ones(solver.ndof)
        free[np.asarray(solver.fixed_u)] = 0.0
        self.free = jnp.asarray(free.reshape(nelx + 1, nely + 1, 2), dtype=DTYPE)
        self.Px = jnp.asarray(_interp_1d(nelx, c), dtype=DTYPE)
        self.Py = jnp.asarray(_interp_1d(nely, c), dtype=DTYPE)
        W = _galerkin_blocks(c)
        self.W = jnp.asarray(W, dtype=DTYPE)
        G = np.einsum("lai,qab,lbj->qlij", W, self.Kq_np, W)                          # (4, c^2, 8, 8)
        self.Gflat = jnp.asarray(G.reshape(4 * c * c, 64), dtype=DTYPE)
        IX, IY = np.meshgrid(np.arange(self.ncx), np.arange(self.ncy), indexing="ij")
        IX, IY = IX.ravel(), IY.ravel()
        cn = [(self.ncy + 1) * (IX + dx) + (IY + dy) for dx, dy in _OFF]
        cedof = np.zeros((self.nE, 8), dtype=np.int32)
        for k in range(4):
            cedof[:, 2 * k] = 2 * cn[k]
            cedof[:, 2 * k + 1] = 2 * cn[k] + 1
        self.cedof = jnp.asarray(cedof)
        # elements touching a fixed dof: their coarse contribution must drop the fixed rows/columns
        edof = np.asarray(solver.edof)
        m_e = free[edof]                                                              # (ne, 8)
        fe = np.where(m_e.min(axis=1) < 1.0)[0]
        self.fe_idx = jnp.asarray(fe.astype(np.int32))
        self.fe_m = jnp.asarray(m_e[fe], dtype=DTYPE)
        self.fe_l = jnp.asarray(((fe // nely) % c) * c + (fe % nely) % c, dtype=jnp.int32)
        self.fe_E = jnp.asarray((fe // nely // c) * self.ncy + (fe % nely) // c, dtype=jnp.int32)
        self.n_fixed_el = int(fe.size)
        self.mode, self.nu = mode, int(nu)
        if mode == "vcycle":
            dims = [(nelx, nely)]
            while (dims[-1][0] % 2 == 0 and dims[-1][1] % 2 == 0
                   and 2 * (dims[-1][0] + 1) * (dims[-1][1] + 1) > max_coarse_dof):
                dims.append((dims[-1][0] // 2, dims[-1][1] // 2))
            assert len(dims) >= 2, "grid too small or odd for a V-cycle"
            self.dims = dims
            W2 = _galerkin_blocks(2)
            self.W2 = jnp.asarray(W2, dtype=DTYPE)
            self.G2flat = jnp.asarray(np.einsum("lai,qab,lbj->qlij", W2, self.Kq_np, W2).reshape(16, 64), dtype=DTYPE)
            self.fe_l2 = jnp.asarray(((fe // nely) % 2) * 2 + (fe % nely) % 2, dtype=jnp.int32)
            self.fe_E2 = jnp.asarray((fe // nely // 2) * (nely // 2) + (fe % nely) // 2, dtype=jnp.int32)
            nxL, nyL = dims[-1]
            IX, IY = np.meshgrid(np.arange(nxL), np.arange(nyL), indexing="ij")
            IX, IY = IX.ravel(), IY.ravel()
            cn = [(nyL + 1) * (IX + dx) + (IY + dy) for dx, dy in _OFF]
            ced = np.zeros((nxL * nyL, 8), dtype=np.int32)
            for k in range(4):
                ced[:, 2 * k] = 2 * cn[k]
                ced[:, 2 * k + 1] = 2 * cn[k] + 1
            self.cedof_L = jnp.asarray(ced)
            self.ncdof_L = 2 * (nxL + 1) * (nyL + 1)

    # ------------------------------------------------------------------------------------- operator pieces
    def gp_scale(self, solver, d, Ee, Gce, ft):
        """Per-element per-Gauss-point moduli exactly as ``solver.u_stiffness`` forms them; (nelx, nely, 4)."""
        dq = d[solver.conn] @ N_AT_GP.T
        deg = solver.degradation(dq, Ee[:, None], Gce[:, None], ft[:, None]) + solver.kres
        return (deg * Ee[:, None]).reshape(self.nelx, self.nely, 4)

    def apply_K(self, S, V):
        """K V for nodal V (nelx+1, nely+1, 2) with element stiffness sum_q S_q Kq (fused elementwise)."""
        ve = [V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]]
        vj = [ve[j // 2][..., j % 2] for j in range(8)]
        Sq = [S[..., q] for q in range(4)]
        K = self.Kq_np
        fe = []
        for i in range(8):
            acc = None
            for j in range(8):
                a_ij = sum(float(K[q, i, j]) * Sq[q] for q in range(4))
                acc = a_ij * vj[j] if acc is None else acc + a_ij * vj[j]
            fe.append(acc)
        f = [jnp.stack([fe[2 * k], fe[2 * k + 1]], axis=-1) for k in range(4)]
        out = jnp.zeros_like(V)
        return out.at[:-1, :-1].add(f[0]).at[1:, :-1].add(f[1]).at[1:, 1:].add(f[2]).at[:-1, 1:].add(f[3])

    def diag(self, S):
        """Diagonal of the assembled stiffness (nodal array)."""
        Kd = np.stack([np.diag(self.Kq_np[q]) for q in range(4)])                    # (4, 8)
        de = [sum(float(Kd[q, i]) * S[..., q] for q in range(4)) for i in range(8)]
        f = [jnp.stack([de[2 * k], de[2 * k + 1]], axis=-1) for k in range(4)]
        out = jnp.zeros((self.nelx + 1, self.nely + 1, 2), dtype=S.dtype)
        return out.at[:-1, :-1].add(f[0]).at[1:, :-1].add(f[1]).at[1:, 1:].add(f[2]).at[:-1, 1:].add(f[3])

    def restrict(self, F):
        """P^T F: fine nodal (nelx+1, nely+1, 2) -> coarse nodal (ncx+1, ncy+1, 2)."""
        return jnp.einsum("iyc,yj->ijc", jnp.einsum("xi,xyc->iyc", self.Px, F), self.Py)

    def prolong(self, C):
        """P C: coarse nodal -> fine nodal (bilinear)."""
        return jnp.einsum("xjc,yj->xyc", jnp.einsum("xi,ijc->xjc", self.Px, C), self.Py)

    def coarse_inverse(self, S):
        """Dense inverse of the Galerkin coarse operator P^T (M K M) P (M = free-dof mask)."""
        c = self.c
        Sb = S.reshape(self.ncx, c, self.ncy, c, 4).transpose(0, 2, 4, 1, 3).reshape(self.nE, 4 * c * c)
        Kc = (Sb @ self.Gflat).reshape(self.nE, 8, 8)
        if self.n_fixed_el:
            Ke = jnp.einsum("nq,qij->nij", S.reshape(-1, 4)[self.fe_idx], self.Kq)
            dK = Ke * (1.0 - self.fe_m[:, :, None] * self.fe_m[:, None, :])
            Wf = self.W[self.fe_l]
            Kc = Kc.at[self.fe_E].add(-jnp.einsum("nai,nab,nbj->nij", Wf, dK, Wf))
        A = jnp.zeros((self.ncdof, self.ncdof), dtype=S.dtype).at[self.cedof[:, :, None], self.cedof[:, None, :]].add(Kc)
        return self._dense_inverse(A)

    def _dense_inverse(self, A):
        A = 0.5 * (A + A.T)
        L = jnp.linalg.cholesky(A)
        Ainv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(A.shape[0], dtype=A.dtype))
        return 0.5 * (Ainv + Ainv.T)

    @staticmethod
    def _lambda_max(apply, dinv, shape, iters=12):
        """Power iteration for lambda_max(D^-1 A) (deterministic start with high-frequency content)."""
        v = jax.random.normal(jax.random.PRNGKey(7), shape, dtype=dinv.dtype) * (dinv > 0)

        def body(_, v):
            w = dinv * apply(v)
            return w / jnp.maximum(jnp.sqrt(jnp.sum(w * w)), 1e-300)

        v = jax.lax.fori_loop(0, iters, body, v / jnp.sqrt(jnp.sum(v * v)))
        return jnp.sum(v * (dinv * apply(v))) / jnp.sum(v * v)

    def hierarchy(self, S):
        """Galerkin element matrices on levels 1..L, smoother data per level, dense coarsest inverse."""
        nx1, ny1 = self.dims[1]
        Sb = S.reshape(nx1, 2, ny1, 2, 4).transpose(0, 2, 4, 1, 3).reshape(nx1 * ny1, 16)
        K1 = (Sb @ self.G2flat).reshape(nx1 * ny1, 8, 8)
        if self.n_fixed_el:
            Ke = jnp.einsum("nq,qij->nij", S.reshape(-1, 4)[self.fe_idx], self.Kq)
            dK = Ke * (1.0 - self.fe_m[:, :, None] * self.fe_m[:, None, :])
            Wf = self.W2[self.fe_l2]
            K1 = K1.at[self.fe_E2].add(-jnp.einsum("nai,nab,nbj->nij", Wf, dK, Wf))
        Ks = [None, K1.reshape(nx1, ny1, 8, 8)]
        for lev in range(2, len(self.dims)):
            nx, ny = self.dims[lev]
            Kf = Ks[-1].reshape(nx, 2, ny, 2, 8, 8).transpose(0, 2, 1, 3, 4, 5).reshape(nx, ny, 4, 8, 8)
            Ks.append(jnp.einsum("lai,xylab,lbj->xyij", self.W2, Kf, self.W2))
        m = self.free
        A0 = lambda v: m * self.apply_K(S, m * v)
        d0 = m / jnp.maximum(jnp.abs(self.diag(S)), 1e-14)
        apply = [A0] + [(lambda v, K=K: _elem_apply(K, v)) for K in Ks[1:-1]]
        dinv = [d0] + [1.0 / jnp.maximum(jnp.abs(_elem_diag(K)), 1e-300) for K in Ks[1:-1]]
        omega = [(4.0 / 3.0) / (1.05 * self._lambda_max(apply[k], dinv[k], dinv[k].shape)) for k in range(len(apply))]
        KL = Ks[-1]
        A = jnp.zeros((self.ncdof_L, self.ncdof_L), dtype=S.dtype).at[
            self.cedof_L[:, :, None], self.cedof_L[:, None, :]].add(KL.reshape(-1, 8, 8))
        return apply, dinv, omega, self._dense_inverse(A)

    def vcycle(self, hier, r, level=0):
        apply, dinv, omega, AinvL = hier
        if level == len(apply):
            nxL, nyL = self.dims[-1]
            return (AinvL @ r.reshape(-1)).reshape(nxL + 1, nyL + 1, 2)
        A, D, w = apply[level], dinv[level], omega[level]
        x = w * D * r
        for _ in range(self.nu - 1):
            x = x + w * D * (r - A(x))
        rc = r - A(x)
        if level == 0:
            rc = self.free * rc
        e = _prolong2(self.vcycle(hier, _restrict2(rc), level + 1))
        x = x + (self.free * e if level == 0 else e)
        for _ in range(self.nu):
            x = x + w * D * (r - A(x))
        return x

    # ------------------------------------------------------------------------------------------------- solve
    def solve(self, S, u_fixed_full, x0_full, tol, atol, maxiter, two_level=True):
        """``u = u_fixed + x`` with ``x`` on free dofs and ``K_ff x = -(K u_fixed)_f``; nodal arrays
        ``(nelx+1, nely+1, 2)``. Returns ``(U, iterations)``."""
        m = self.free
        A = lambda v: m * self.apply_K(S, m * v)
        b = -m * self.apply_K(S, u_fixed_full)
        inv_diag = m / jnp.maximum(jnp.abs(self.diag(S)), 1e-14)
        if two_level and self.mode == "vcycle":
            hier = self.hierarchy(S)
            Minv = lambda r: self.vcycle(hier, r)
        elif two_level:
            Ainv = self.coarse_inverse(S)
            shp = (self.ncx + 1, self.ncy + 1, 2)
            Minv = lambda r: inv_diag * r + m * self.prolong((Ainv @ self.restrict(r).reshape(-1)).reshape(shp))
        else:
            Minv = lambda r: inv_diag * r
        dot = lambda u, v: jnp.sum(u * v)
        atol2 = jnp.maximum(jnp.square(tol) * dot(b, b), jnp.square(atol))

        def cond(v):
            return (dot(v[1], v[1]) > atol2) & (v[4] < maxiter)

        def body(v):
            x, r, gamma, p, k = v
            Ap = A(p)
            alpha = gamma / dot(p, Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            z = Minv(r)
            gamma_new = dot(r, z)
            return x, r, gamma_new, z + (gamma_new / gamma) * p, k + 1

        x0 = m * x0_full
        r0 = b - A(x0)
        z0 = Minv(r0)
        x, _, _, _, k = jax.lax.while_loop(cond, body, (x0, r0, dot(r0, z0), z0, jnp.asarray(0, jnp.int32)))
        return u_fixed_full + x, k


def _ct_progress(i, uy, R, max_d, its, steps):
    import time as _time
    print(f"[ct step {int(i)}/{int(steps)} {_time.strftime('%H:%M:%S')}] u {float(uy):.5f}  R {float(R):.5e}  "
          f"max d {float(max_d):.3f}  cg its {int(its)}", flush=True)


@partial(jax.jit, static_argnums=(0, 6, 7, 8))
def _forward_compact_tension(solver, x, strength_multiplier, toughness_multiplier, beta, eta, tol, maxiter, progress):
    rho, Ee, Gce_base, strength_base = solver.material_fields(x, beta=beta, eta=eta)
    Gce = Gce_base * toughness_multiplier
    strength_e = strength_base * strength_multiplier
    grid = solver.grid_solver
    nodal_shape = (int(solver.nelx) + 1, int(solver.nely) + 1, 2)

    def step(carry, load_index):
        U, H, d = carry
        uy = solver.max_uy * load_index / solver.steps
        uy_prev = solver.max_uy * (load_index - 1.0) / solver.steps
        prescribed = jnp.zeros(solver.ndof, dtype=DTYPE).at[solver.load_dofs].set(uy * solver.load_factors)
        scale = jnp.where(uy_prev > 0, uy / jnp.maximum(uy_prev, 1e-300), 1.0)
        U_guess = U * scale

        def sweep(k, inner):
            U, H, d, Ug, its = inner
            x0 = jnp.where(k == 0, Ug, U).reshape(nodal_shape)
            S = grid.gp_scale(solver, d, Ee, Gce, strength_e)
            Un, n = grid.solve(S, (1.0 - grid.free) * prescribed.reshape(nodal_shape), x0, tol, 1e-12, maxiter, True)
            U = Un.reshape(-1)
            H = solver.update_history(U, H, Ee)
            d = solver.d_solve(H, d, Gce, strength_e, Ee)
            return U, H, d, Ug, its + n

        U, H, d, _, its = jax.lax.fori_loop(0, solver.stagger_iters, sweep,
                                            (U, H, d, U_guess, jnp.asarray(0, jnp.int32)))
        R = solver.reaction(U, d, Ee, Gce, strength_e)
        G = solver.fracture_energy(d, Gce)
        if progress:
            jax.debug.callback(partial(_ct_progress, steps=solver.steps), load_index, uy, R, jnp.max(d), its)
        return (U, H, d), (uy, R, G, jnp.max(d), jnp.mean(d), d, its)

    load_indices = jnp.arange(1, solver.steps + 1, dtype=DTYPE)
    (U, H, d), hist = jax.lax.scan(step, (solver.U0, solver.H0, solver.d0), load_indices)
    displacements, reactions, fracture_energies, max_damage, mean_damage, damage_history, cg_iterations = hist
    return {"rho": rho, "displacements": displacements, "reactions": reactions, "cg_iterations": cg_iterations,
            "absorbed_work": trapz_from_zero(jnp.abs(reactions), displacements),
            "peak_reaction": jnp.max(jnp.abs(reactions)), "fracture_energies": fracture_energies,
            "max_damage": max_damage, "mean_damage": mean_damage, "damage_history": damage_history,
            "final_damage": d, "final_displacement": U, "final_history": H}


def forward_compact_tension(solver, x, strength_multiplier, toughness_multiplier, beta, eta, tol=1e-8,
                            maxiter=60000, progress=False, coarsen=32, mode="vcycle", nu=2):
    """Load history of a compact-tension specimen with warm-started multigrid displacement solves.

    The first sweep of each load step starts from the previous solution scaled by the load ratio (exact in the
    linear range), later sweeps from the previous sweep; CG runs to tolerance ``tol`` (absolute ``1e-12``) with an
    iteration cap of ``maxiter``. Same physics and outputs as ``forward_sample`` (stress histories are not formed).
    """
    if getattr(solver, "grid_solver", None) is None:
        solver.grid_solver = GridSolver(solver, int(coarsen), mode=mode, nu=int(nu))
    return _forward_compact_tension(solver, x, strength_multiplier, toughness_multiplier, beta, eta,
                                    float(tol), int(maxiter), bool(progress))
