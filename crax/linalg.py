"""Matrix-free assembly helpers and the preconditioned conjugate-gradient solver.

Element matrices are kept as a dense ``(ne, k, k)`` array; the global operator is applied by gather, element
product and scatter-add. Linear solves use Jacobi-preconditioned CG (``jax.scipy.sparse.linalg.cg``) with relative
tolerance ``1e-8`` and absolute tolerance ``1e-12``. Under ``ad_mode="implicit"`` the solve is wrapped in
``jax.lax.custom_linear_solve``, so reverse-mode differentiation solves the transposed system instead of unrolling the
CG iterations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from .mesh import DTYPE

LINEAR_SOLVE_AD_MODES = ("implicit", "unrolled")


def make_matvec(edof, ndof, element_matrices):
    """Global matrix-vector product ``v -> K v`` for element matrices ``(ne, k, k)`` with dof map ``edof``."""
    def matvec(v):
        fe = jnp.einsum('eij,ej->ei', element_matrices, v[edof])
        return jnp.zeros(ndof, dtype=DTYPE).at[edof].add(fe)
    return matvec


def assembled_diagonal(edof, ndof, element_matrices):
    """Diagonal of the assembled global matrix."""
    de = jax.vmap(jnp.diag)(element_matrices)
    return jnp.zeros(ndof, dtype=DTYPE).at[edof].add(de)


def jacobi_preconditioner(diagonal, omega: float = 1.0):
    """Diagonal (Jacobi) preconditioner ``r -> omega * r / diag`` (zero diagonal entries replaced by one)."""
    safe_diagonal = jnp.where(
        jnp.abs(diagonal) > jnp.asarray(1.0e-12, dtype=diagonal.dtype),
        diagonal,
        jnp.ones_like(diagonal),
    )
    omega_array = jnp.asarray(omega, dtype=diagonal.dtype)

    @jax.jit
    def apply(values):
        return omega_array * values / safe_diagonal

    return apply


def cg_solve(matvec, rhs, diagonal, tol=1e-8, maxiter=10000, preconditioner=None, ad_mode="unrolled"):
    """Solve the SPD system ``matvec(x) = rhs`` by preconditioned CG.

    ``diagonal`` defines the default Jacobi preconditioner when ``preconditioner`` is None. ``ad_mode`` is
    ``"implicit"`` (differentiate the solved system) or ``"unrolled"`` (plain solve; used inside custom VJPs where
    the solve itself is never differentiated).
    """
    inv_diag = 1.0 / jnp.maximum(jnp.abs(diagonal), 1e-14)
    M = (lambda r: inv_diag * r) if preconditioner is None else preconditioner

    def solve_fn(matvec_fn, b):
        sol, _ = cg(matvec_fn, b, M=M, tol=tol, atol=1e-12, maxiter=maxiter)
        return sol

    if ad_mode == "implicit":
        return jax.lax.custom_linear_solve(
            matvec,
            rhs,
            solve_fn,
            transpose_solve=solve_fn,
            symmetric=True,
        )
    if ad_mode != "unrolled":
        raise ValueError(f"unknown linear solve AD mode {ad_mode!r}")
    return solve_fn(matvec, rhs)
