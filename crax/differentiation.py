"""Differentiation of the non-smooth parts of the fracture solve.

Two schemes are implemented (paper, SI Section S1, *Differentiation used in optimization*):

``straight-through``
    Used to optimize the paper designs. The forward pass keeps the exact, non-smooth operations (``max``, positive
    part, clipping), and only the backward pass replaces their derivatives by logistic weights of temperature
    ``tau`` (``1e-3``). The four projected Newton iterations of the damage solve are unrolled and every linear solve
    is differentiated implicitly.

``exact-adjoint``
    The implicit-function-theorem gradient of the bound-constrained damage problem: the projected damage update is
    followed by an active-set Newton polish that drives the stationarity residual to machine level, and its VJP
    freezes the active set (nodes at a bound) and solves one adjoint system on the inactive set
    (:func:`damage_solve_exact_adjoint`; written out in SI Section S1.9). Used for the gradient checks, the
    exact-adjoint re-optimization and inverse identification.

The primitives below take a ``mode`` argument: ``"hard"`` (plain JAX derivatives) or ``"straight-through"``.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .linalg import cg_solve
from .mesh import DTYPE

PRIMITIVE_MODES = ("hard", "straight-through")
OBJECTIVE_SMOOTHING_MODES = ("hard", "straight-through")


def _safe_tau(tau):
    return jnp.maximum(jnp.asarray(tau, dtype=DTYPE), jnp.asarray(1e-12, dtype=DTYPE))


@jax.custom_vjp
def _ste_max(a, b, tau):
    return jnp.maximum(a, b)


def _ste_max_fwd(a, b, tau):
    y = jnp.maximum(a, b)
    return y, (a, b, _safe_tau(tau))


def _ste_max_bwd(res, g):
    a, b, tau = res
    wb = jax.nn.sigmoid((b - a) / tau)
    wa = 1.0 - wb
    return g * wa, g * wb, jnp.zeros_like(tau)


_ste_max.defvjp(_ste_max_fwd, _ste_max_bwd)


@jax.custom_vjp
def _ste_positive_part(z, tau):
    return jnp.maximum(z, 0.0)


def _ste_positive_part_fwd(z, tau):
    y = jnp.maximum(z, 0.0)
    return y, (z, _safe_tau(tau))


def _ste_positive_part_bwd(res, g):
    z, tau = res
    return g * jax.nn.sigmoid(z / tau), jnp.zeros_like(tau)


_ste_positive_part.defvjp(_ste_positive_part_fwd, _ste_positive_part_bwd)


def _unbroadcast_cotangent(grad, target):
    target = jnp.asarray(target)
    while grad.ndim > target.ndim:
        grad = jnp.sum(grad, axis=0)
    for axis, size in enumerate(target.shape):
        if size == 1:
            grad = jnp.sum(grad, axis=axis, keepdims=True)
    return jnp.reshape(grad, target.shape)


@jax.custom_vjp
def _ste_clip_bounds(x, lower, upper, tau):
    return jnp.clip(x, lower, upper)


def _ste_clip_bounds_fwd(x, lower, upper, tau):
    y = jnp.clip(x, lower, upper)
    return y, (x, lower, upper, _safe_tau(tau))


def _ste_clip_bounds_bwd(res, g):
    x, lower, upper, tau = res
    lower_weight = jax.nn.sigmoid((x - lower) / tau)
    upper_weight = jax.nn.sigmoid((x - upper) / tau)
    dx = lower_weight - upper_weight
    dlower = 1.0 - lower_weight
    dupper = upper_weight
    return (
        g * dx,
        _unbroadcast_cotangent(g * dlower, lower),
        _unbroadcast_cotangent(g * dupper, upper),
        jnp.zeros_like(tau),
    )


_ste_clip_bounds.defvjp(_ste_clip_bounds_fwd, _ste_clip_bounds_bwd)


def _check_mode(mode):
    if mode not in PRIMITIVE_MODES:
        raise ValueError(f"unknown differentiation mode {mode!r}; expected one of {PRIMITIVE_MODES}")


def positive_part(z, tau, mode="hard"):
    """``max(z, 0)``; in straight-through mode the backward pass uses ``sigmoid(z / tau)``."""
    _check_mode(mode)
    if mode == "hard":
        return jnp.maximum(z, 0.0)
    return _ste_positive_part(z, jnp.asarray(tau, dtype=DTYPE))


def irreversible_max(old, trial, tau, mode="hard"):
    """Irreversibility ``max(old, trial)``; straight-through keeps the hard value, smooths the backward pass."""
    _check_mode(mode)
    if mode == "hard":
        return jnp.maximum(old, trial)
    return _ste_max(old, trial, jnp.asarray(tau, dtype=DTYPE))


def clip_bounds(x, lower, upper, tau, mode="hard"):
    """Bounded update ``clip(x, lower, upper)`` with optional straight-through derivatives."""
    _check_mode(mode)
    if mode == "hard":
        return jnp.clip(x, lower, upper)
    return _ste_clip_bounds(x, lower, upper, jnp.asarray(tau, dtype=DTYPE))


def clip01(x, tau, mode="hard"):
    return clip_bounds(x, 0.0, 1.0, tau, mode=mode)


def smooth_objective_max(values, temperature=0.05, mode="straight-through", axis=None):
    """Maximum with an optional straight-through derivative.

    ``straight-through`` returns the hard maximum in the forward pass and differentiates a log-sum-exp maximum of
    temperature ``temperature * max|values|``, which keeps reported peak loads physical while avoiding gradients that
    see only one load step.
    """
    values = jnp.asarray(values, dtype=DTYPE)
    if mode == "hard":
        return jnp.max(values, axis=axis)
    if mode != "straight-through":
        raise ValueError(f"unknown objective smoothing mode {mode!r}")
    softness = _safe_tau(temperature)
    hard = jnp.max(values, axis=axis)
    shifted = values - jnp.expand_dims(hard, axis) if axis is not None else values - hard
    scale = jnp.maximum(jnp.max(jnp.abs(values)), jnp.asarray(1e-12, dtype=DTYPE))
    tau = softness * scale
    smooth = hard + tau * jax.nn.logsumexp(shifted / tau, axis=axis)
    return jax.lax.stop_gradient(hard - smooth) + smooth


def primitive_max(values, temperature=0.05, mode="hard", axis=None):
    """Physics-level maximum (e.g. the major principal stress) with the primitive mode names."""
    _check_mode(mode)
    if mode == "hard":
        return jnp.max(values, axis=axis)
    return smooth_objective_max(values, temperature=temperature, mode="straight-through", axis=axis)


# ---------------------------------------------------------------------------------------------------------------
# Exact adjoint of the projected damage solve
# ---------------------------------------------------------------------------------------------------------------
_ADJOINT_BOUND_TOL = 1e-9


def damage_residual(solver, d, H, Gce, strength_e, Ee):
    """Assembled nodal gradient of the PF-CZM damage energy at ``d`` (polynomial form)."""
    elem_grad = jax.grad(solver.damage_element_energy, argnums=6)
    r_e = jax.vmap(elem_grad)(solver.detJ, solver.gradN, H, Gce, strength_e, Ee, d[solver.conn])
    return jnp.zeros((solver.nnode,), dtype=DTYPE).at[solver.conn].add(r_e)


def damage_operator(solver, d, H, Gce, strength_e, Ee):
    """Matrix-free damage Hessian matvec and its diagonal at ``d``."""
    conn = solver.conn
    elem_hess = jax.hessian(solver.damage_element_energy, argnums=6)
    K_e = jax.vmap(elem_hess)(solver.detJ, solver.gradN, H, Gce, strength_e, Ee, d[conn])
    diag = jnp.zeros((solver.nnode,), dtype=DTYPE).at[conn].add(jax.vmap(jnp.diag)(K_e))

    def Kv(v):
        return jnp.zeros((solver.nnode,), dtype=DTYPE).at[conn].add(
            jnp.einsum("eij,ej->ei", K_e, v[conn])
        )

    return Kv, diag


def _damage_lower_bound(solver, d_old):
    return jnp.maximum(d_old, solver.d0).at[solver.d_fixed].set(1.0)


def _damage_active_partition(solver, d, lower):
    """Nodes not held by a seeded crack, those at the lower bound, and the inactive set (strictly between the
    bounds); the active set, at a bound, is the rest of the free nodes."""
    free_mask = jnp.ones((solver.nnode,), dtype=bool).at[solver.d_fixed].set(False)
    at_lower = d <= lower + _ADJOINT_BOUND_TOL
    at_upper = d >= 1.0 - _ADJOINT_BOUND_TOL
    inactive = free_mask & (~at_lower) & (~at_upper)
    return free_mask, at_lower, inactive


def polish_projected_damage(solver, d_star, H, d_old, Gce, strength_e, Ee):
    """Active-set Newton polish of the projected damage solve (complementarity polish).

    The active set of the projected Newton iteration can settle into a 2-cycle instead of converging, leaving a
    nonzero stationarity residual. This polish reruns the active-set Newton iteration with the polynomial residual
    (consistent with the adjoint), tight CG tolerances and complementarity-based liftoff, which drives the KKT
    residual to machine level as the implicit adjoint requires. ``solver.adjoint_polish_sweeps`` sweeps (paper: 4;
    0 disables the polish, as in the "no polish" columns of SI Table S10).
    """
    lower = _damage_lower_bound(solver, d_old)
    free_mask = jnp.ones((solver.nnode,), dtype=bool).at[solver.d_fixed].set(False)

    def sweep(_, d_current):
        residual = damage_residual(solver, d_current, H, Gce, strength_e, Ee)
        Kv, diag = damage_operator(solver, d_current, H, Gce, strength_e, Ee)
        reg = 1e-10 + 1e-8 * jnp.mean(jnp.abs(diag))
        # nodes updated by this sweep: off the bounds, or at the lower bound with a residual that lifts them off
        free_set = (
            free_mask
            & ((d_current - lower > _ADJOINT_BOUND_TOL) | (residual < -1e-14))
            & (d_current < 1.0 - _ADJOINT_BOUND_TOL)
        )

        def K_free(v):
            masked = jnp.where(free_set, v, 0.0)
            return jnp.where(free_set, Kv(masked) + reg * masked, v)

        rhs = jnp.where(free_set, -residual, 0.0)
        diag_solve = jnp.where(free_set, jnp.abs(diag) + reg, 1.0)
        delta = cg_solve(K_free, rhs, diag_solve, tol=1e-12, maxiter=solver.cg_maxiter, ad_mode="unrolled")
        return jnp.clip(d_current + jnp.where(free_set, delta, 0.0), lower, 1.0)

    return jax.lax.fori_loop(0, int(solver.adjoint_polish_sweeps), sweep, d_star)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def damage_solve_exact_adjoint(solver, H, d_old, Gce, strength_e, Ee):
    """Projected active-set damage solve with a semi-smooth implicit adjoint.

    Forward: the projected damage update followed by :func:`polish_projected_damage`.
    Backward: with the active set of the converged solution frozen (nodes at a bound), one adjoint system on the
    inactive set ``I`` (nodes strictly between the bounds),

        K_II lam_I = g_I                 (K = Hessian of the damage energy at d*)
        theta_bar  = -(dr_I/dtheta)^T lam_I
        d_old_bar  = g_L - (K lam)_L     on nodes L held at the lower bound,

    the implicit-function-theorem gradient of the bound-constrained stationarity system (SI Section S1.9).
    """
    d_star = solver.d_solve_projected(H, d_old, Gce, strength_e, Ee)
    return polish_projected_damage(solver, d_star, H, d_old, Gce, strength_e, Ee)


def _damage_solve_exact_adjoint_fwd(solver, H, d_old, Gce, strength_e, Ee):
    d_star = damage_solve_exact_adjoint(solver, H, d_old, Gce, strength_e, Ee)
    return d_star, (H, d_old, Gce, strength_e, Ee, d_star)


def _damage_solve_exact_adjoint_bwd(solver, residuals, g):
    H, d_old, Gce, strength_e, Ee, d_star = residuals
    lower = _damage_lower_bound(solver, d_old)
    free_mask, at_lower, inactive = _damage_active_partition(solver, d_star, lower)

    Kv, diag = damage_operator(solver, d_star, H, Gce, strength_e, Ee)
    reg = 1e-10 + 1e-8 * jnp.mean(jnp.abs(diag))

    def K_inactive(v):
        masked = jnp.where(inactive, v, 0.0)
        return jnp.where(inactive, Kv(masked) + reg * masked, v)

    rhs = jnp.where(inactive, g, 0.0)
    diag_solve = jnp.where(inactive, jnp.abs(diag) + reg, 1.0)
    lam = cg_solve(K_inactive, rhs, diag_solve, tol=1e-12, maxiter=solver.cg_maxiter, ad_mode="unrolled")
    lam = jnp.where(inactive, lam, 0.0)

    _, vjp_theta = jax.vjp(
        lambda H_in, Gc_in, ft_in, E_in: damage_residual(solver, d_star, H_in, Gc_in, ft_in, E_in),
        H,
        Gce,
        strength_e,
        Ee,
    )
    H_bar, Gc_bar, ft_bar, E_bar = vjp_theta(-lam)

    # Nodes held at the lower bound track d_old directly; their cotangent is the direct term plus the coupling
    # through the inactive-set solution.
    bound_from_old = free_mask & at_lower & (d_old >= solver.d0)
    d_old_bar = jnp.where(bound_from_old, g - Kv(lam), 0.0)
    return (H_bar, d_old_bar, Gc_bar, ft_bar, E_bar)


damage_solve_exact_adjoint.defvjp(_damage_solve_exact_adjoint_fwd, _damage_solve_exact_adjoint_bwd)
