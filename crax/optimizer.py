"""Method of moving asymptotes with gated projection continuation (SI Section S2).

Each iteration: (1) the gradient of the batch loss (CVaR of ``-W_s / W_ref`` over fresh realizations plus
regularizers, straight-through or exact-adjoint backward pass), filtered by the sensitivity filter; (2) one MMA
step with the physical volume (and optional stiffness floor and local-volume minimum) as constraints, followed by the
exact shift projection of the physical volume; (3) the continuation gate, which multiplies ``beta`` by
``beta_factor`` once the design has stabilized at the current ``beta`` and every constraint is feasible, unless the
sharper projection would saturate the projection slope or break the local-volume bound; (4) a convergence test.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import disorder as disorder_mod
from .config import Recipe
from .filters import gray_fraction, projection_slope_stats
from .mesh import DTYPE
from .objectives import (LossSettings, as_float_dict, local_volume_min_aggregate, make_fixed_batch_loss,
                         make_resampled_batch_loss, objective_scale, stiffness_terms, uses_stiffness_floor)


# ---------------------------------------------------------------------------------------------------------------
# MMA step
# ---------------------------------------------------------------------------------------------------------------
def filter_sensitivity(solver, grad, active_mask):
    """Linear sensitivity filter of a design gradient (non-finite and fixed entries zeroed)."""
    df = jnp.where(active_mask & jnp.isfinite(grad), grad, 0.0)
    df = solver.linear_filter_field(df)
    return jnp.where(active_mask & jnp.isfinite(df), df, 0.0)


def mma_step(solver, x, objective_grad, constraints, constraint_grads, solid_mask, void_mask, beta, eta,
             move_limit, mma_state, volfrac, asymptote_width=0.35, asymptote_increase=1.2, asymptote_decrease=0.7,
             dual_iters=80, dual_step=5.0, dual_max=1.0e6):
    """One multi-constraint MMA update followed by the exact physical-volume projection.

    The separable subproblem uses the usual reciprocal MMA approximation (Svanberg 1987); its dual is solved by a
    projected-gradient iteration. ``constraints`` are values ``g_i <= 0`` with gradients ``constraint_grads``.
    Returns ``(x_next, max dual, physical volume at zero dual, new state)``.
    """
    active_mask = ~(solid_mask | void_mask)
    x = solver.apply_masks(x, solid_mask, void_mask)
    df = filter_sensitivity(solver, objective_grad, active_mask)

    g = jnp.asarray(constraints, dtype=DTYPE).reshape((-1,))
    dg = jnp.asarray(constraint_grads, dtype=DTYPE)
    if dg.ndim == 2:
        dg = dg[None, :, :]
    dg = jnp.stack([filter_sensitivity(solver, dg[i], active_mask) for i in range(int(dg.shape[0]))], axis=0)

    width = jnp.asarray(max(float(asymptote_width), 1e-3), dtype=DTYPE)
    move = jnp.asarray(min(float(move_limit), max(float(move_limit), 1e-6)), dtype=DTYPE)
    lower_move = jnp.maximum(solver.xmin, x - move)
    upper_move = jnp.minimum(1.0, x + move)
    min_gap = jnp.asarray(max(min(float(asymptote_width) * 0.05, 0.05), 1e-3), dtype=DTYPE)

    if mma_state is None:
        lower_asym = x - width
        upper_asym = x + width
        lam0 = jnp.zeros_like(g)
    else:
        x_old1 = mma_state.get("x_old1", x)
        x_old2 = mma_state.get("x_old2", x_old1)
        old_low = mma_state.get("low", x - width)
        old_upp = mma_state.get("upp", x + width)
        same_direction = (x - x_old1) * (x_old1 - x_old2) > 0.0
        factor = jnp.where(same_direction, float(asymptote_increase), float(asymptote_decrease))
        lower_asym = x - factor * (x_old1 - old_low)
        upper_asym = x + factor * (old_upp - x_old1)
        old_lam = jnp.asarray(mma_state.get("lambda", jnp.zeros_like(g)), dtype=DTYPE)
        lam0 = old_lam if old_lam.shape == g.shape else jnp.zeros_like(g)

    max_span = jnp.asarray(max(1.0, 4.0 * float(asymptote_width)), dtype=DTYPE)
    lower_asym = jnp.maximum(lower_asym, x - max_span)
    upper_asym = jnp.minimum(upper_asym, x + max_span)
    lower_asym = jnp.minimum(lower_asym, lower_move - min_gap)
    upper_asym = jnp.maximum(upper_asym, upper_move + min_gap)

    distance_upper = jnp.maximum(upper_asym - x, 1e-6)
    distance_lower = jnp.maximum(x - lower_asym, 1e-6)
    active = active_mask[None, :, :]
    eps = jnp.asarray(1.0e-12, dtype=DTYPE)
    p0 = jnp.where(active_mask, jnp.maximum(df, 0.0) * distance_upper**2 + eps, 0.0)
    q0 = jnp.where(active_mask, jnp.maximum(-df, 0.0) * distance_lower**2 + eps, 0.0)
    P = jnp.where(active, jnp.maximum(dg, 0.0) * distance_upper[None, :, :]**2 + eps, 0.0)
    Q = jnp.where(active, jnp.maximum(-dg, 0.0) * distance_lower[None, :, :]**2 + eps, 0.0)
    constraint_offsets = g - jnp.sum(P / distance_upper[None, :, :] + Q / distance_lower[None, :, :], axis=(1, 2))

    def candidate(lam):
        weighted_p = p0 + jnp.sum(lam[:, None, None] * P, axis=0) + eps
        weighted_q = q0 + jnp.sum(lam[:, None, None] * Q, axis=0) + eps
        sqrt_p = jnp.sqrt(weighted_p)
        sqrt_q = jnp.sqrt(weighted_q)
        x_sub = (sqrt_p * lower_asym + sqrt_q * upper_asym) / jnp.maximum(sqrt_p + sqrt_q, eps)
        x_sub = jnp.clip(x_sub, lower_move, upper_move)
        x_sub = jnp.where(active_mask, x_sub, x)
        return solver.apply_masks(x_sub, solid_mask, void_mask)

    def approx_constraints(x_sub):
        du = jnp.maximum(upper_asym - x_sub, 1e-6)
        dl = jnp.maximum(x_sub - lower_asym, 1e-6)
        return constraint_offsets + jnp.sum(P / du[None, :, :] + Q / dl[None, :, :], axis=(1, 2))

    dual_step_v = jnp.asarray(max(float(dual_step), 1e-9), dtype=DTYPE)
    dual_max_v = jnp.asarray(max(float(dual_max), 1.0), dtype=DTYPE)

    def dual_body(_, lam):
        g_approx = approx_constraints(candidate(lam))
        # scaled update reduces oscillation when constraints have different units
        update = dual_step_v * g_approx / (1.0 + jnp.abs(g_approx))
        return jnp.clip(lam + update, 0.0, dual_max_v)

    lam = jax.lax.fori_loop(0, max(int(dual_iters), 1), dual_body, jnp.clip(lam0, 0.0, dual_max_v))
    x_mma = candidate(lam)
    x_mma = solver.project_physical_volume(x_mma, solid_mask, void_mask, beta=jnp.asarray(beta, dtype=DTYPE),
                                           eta=jnp.asarray(eta, dtype=DTYPE), volfrac=float(volfrac))
    vol_zero = solver.physical_volume(candidate(jnp.zeros_like(g)), beta=jnp.asarray(beta, dtype=DTYPE),
                                      eta=jnp.asarray(eta, dtype=DTYPE))
    new_state = {"x_old1": x_mma, "x_old2": x, "low": lower_asym, "upp": upper_asym, "lambda": lam}
    return x_mma, float(jnp.max(lam)), float(vol_zero), new_state


# ---------------------------------------------------------------------------------------------------------------
# Optimization loop
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class OptimizationResult:
    """Outcome of :func:`run_optimization`.

    ``x`` are the final design variables (after the final projection), ``beta`` the projection sharpness they are
    meant for, ``physical_density`` the projected density at ``beta``, ``history`` one dict per iteration.
    """

    x: np.ndarray
    beta: float
    optimized_beta: float
    physical_density: np.ndarray
    history: list
    termination: str
    objective_scale: float
    recipe: Recipe
    solid_mask: Optional[np.ndarray] = None
    void_mask: Optional[np.ndarray] = None

    @property
    def iterations(self) -> int:
        return len(self.history)

    def design(self, name: str = "optimized"):
        """The final design variables as a :class:`~crax.designs.Design` at the final ``beta``."""
        from .designs import Design
        return Design(x=self.x, beta=self.beta, name=name,
                      metadata={"optimized_beta": self.optimized_beta, "termination": self.termination,
                                "iterations": self.iterations, "objective_scale": self.objective_scale})


def _density_diagnostics(solver, x, beta, eta):
    rho_bar = solver.density_filter(x)
    rho = solver.physical_density(x, beta=jnp.asarray(beta, dtype=DTYPE), eta=jnp.asarray(eta, dtype=DTYPE))
    out = {"physical_rho_gray_frac": float(gray_fraction(rho)), "physical_rho_mean": float(jnp.mean(rho))}
    out.update(projection_slope_stats(rho_bar, beta, eta))
    return out


def _loss_settings(recipe: Recipe, scale: float, stiffness_reference: float) -> LossSettings:
    return LossSettings(
        objective=recipe.objective, objective_scale=float(scale), volume_fraction=float(recipe.volume_fraction),
        cvar_fraction=float(recipe.cvar_fraction), gray_weight=float(recipe.gray_weight),
        local_volume_min=float(recipe.local_volume_min), local_volume_weight=float(recipe.local_volume_weight),
        local_volume_pnorm=float(recipe.local_volume_pnorm), connectivity_weight=float(recipe.connectivity_weight),
        connectivity_target=float(recipe.connectivity_target),
        connectivity_iterations=int(recipe.connectivity_iterations),
        connectivity_power=float(recipe.connectivity_power), stiffness_target=float(recipe.stiffness_target),
        stiffness_reference=float(stiffness_reference), stiffness_tolerance=float(recipe.stiffness_tolerance),
        objective_smoothing=recipe.objective_smoothing, peak_temperature=float(recipe.peak_temperature),
        onset_threshold=float(recipe.onset_threshold), onset_temperature=float(recipe.onset_temperature),
        load_mode=recipe.load_mode, load_cases=recipe.load_cases,
    )


def _save_checkpoint(path: Path, state: dict, mma_state, history: list) -> None:
    payload = {k: np.asarray(jax.device_get(v)) for k, v in state.items()}
    keys = sorted(mma_state.keys()) if isinstance(mma_state, dict) else []
    payload["mma_keys"] = np.asarray(keys, dtype="U16")
    for key in keys:
        payload[f"mma_{key}"] = np.asarray(jax.device_get(mma_state[key]))
    staging = path.with_suffix(".npz.partial")
    with open(staging, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(staging, path)
    history_staging = path.with_name("history.json.partial")
    history_staging.write_text(json.dumps(history))
    os.replace(history_staging, path.with_name("history.json"))


# checkpoints written by the original optimization scripts use these key names
_ORIGINAL_CHECKPOINT_KEYS = {"batch_key": "current_batch_key", "last_raise": "last_beta_raise_iteration",
                             "stage_infeasible": "stage_infeasible_count", "backoffs": "beta_backoff_count",
                             "convergence_count": "convergence_stable_count"}


def _read_checkpoint(path: Path) -> dict:
    """Checkpoint contents; also reads the checkpoints of the original runs (Zenodo bundle), so a paper run can be
    continued, e.g. the 200-iteration extensions of the CRAX-WU-LV seed runs."""
    with np.load(path, allow_pickle=False) as ck:
        data = {k: ck[k] for k in ck.files}
    for new_key, old_key in _ORIGINAL_CHECKPOINT_KEYS.items():
        if new_key not in data and old_key in data:
            data[new_key] = data[old_key]
    return data


def run_optimization(solver, recipe: Recipe, solid_mask=None, void_mask=None, output_dir=None,
                     progress: Optional[Callable[[dict], None]] = None, max_iterations: Optional[int] = None,
                     resume: bool = True) -> OptimizationResult:
    """Optimize the design of ``solver`` (built from ``recipe.problem`` and ``recipe.loading``).

    ``solid_mask`` / ``void_mask`` fix elements (finite specimens); ``output_dir`` enables a checkpoint after every
    iteration (``checkpoint.npz`` + ``history.json``) from which an interrupted run resumes bit-for-bit;
    ``progress`` is called with each history row; ``max_iterations`` overrides ``recipe.max_iterations``.
    """
    maxit = int(recipe.max_iterations if max_iterations is None else max_iterations)
    volfrac = float(recipe.volume_fraction)
    eta = solver.eta_intermediate
    solid_mask = solver.false_design_mask() if solid_mask is None else jnp.asarray(solid_mask, dtype=bool)
    void_mask = solver.false_design_mask() if void_mask is None else jnp.asarray(void_mask, dtype=bool)
    active_mask = ~(solid_mask | void_mask)

    x = solver.initial_design(volfrac, solid_mask, void_mask, dip_amplitude=float(recipe.initial_dip_amplitude))
    if recipe.initial_design:
        loaded = np.load(Path(recipe.initial_design).expanduser())
        if loaded.shape != tuple(x.shape):
            raise ValueError(f"initial design shape {loaded.shape} does not match the grid {tuple(x.shape)}")
        x = solver.apply_masks(jnp.clip(jnp.asarray(loaded, dtype=DTYPE), solver.xmin, 1.0), solid_mask, void_mask)
        x = solver.project_physical_volume(x, solid_mask, void_mask, beta=jnp.asarray(recipe.beta_start, dtype=DTYPE),
                                           eta=jnp.asarray(eta, dtype=DTYPE), volfrac=volfrac)

    dis = recipe.disorder
    basis = disorder_mod.basis_for(solver, dis)
    monitor = disorder_mod.sample(solver, int(recipe.monitor_samples), jax.random.PRNGKey(int(recipe.monitor_seed)),
                                  dis, basis)
    provisional = _loss_settings(recipe, 1.0, 0.0)
    scale = objective_scale(solver, x, disorder_mod.take_first(monitor, int(recipe.scale_samples)), provisional,
                            solid_mask, void_mask, beta_start=float(recipe.beta_start))
    stiffness_reference = 0.0
    if float(recipe.stiffness_target) > 0.0:
        stiffness_reference = recipe.stiffness_reference
        if stiffness_reference is None or float(stiffness_reference) <= 0.0:
            x_ref = solver.apply_masks(jnp.ones_like(x), solid_mask, void_mask)
            stiffness_reference = float(jax.device_get(solver.pre_damage_stiffness(
                x_ref, beta=jnp.asarray(recipe.beta_start, dtype=DTYPE), eta=jnp.asarray(eta, dtype=DTYPE))))
    settings = _loss_settings(recipe, scale, float(stiffness_reference))

    monitor_value = make_fixed_batch_loss(solver, monitor, settings, with_grad=False, stiffness_gate=True)
    if recipe.resample:
        batch_value_and_grad = make_resampled_batch_loss(solver, settings, dis, int(recipe.batch_size), basis,
                                                         with_grad=True, stiffness_gate=False,
                                                         sequential=bool(recipe.sequential_batch))
    else:
        batch_value_and_grad = make_fixed_batch_loss(solver, monitor, settings, with_grad=True, stiffness_gate=False)

    stiffness_constraint = None
    if float(recipe.stiffness_target) > 0.0 and float(stiffness_reference) > 0.0:
        ref_v = jnp.asarray(stiffness_reference, dtype=DTYPE)
        target_v = jnp.asarray(recipe.stiffness_target, dtype=DTYPE)
        eta_v = jnp.asarray(eta, dtype=DTYPE)

        def stiffness_constraint_fn(z, beta_value):
            return target_v - solver.pre_damage_stiffness(z, beta=beta_value, eta=eta_v) / jnp.maximum(ref_v, 1.0e-30)

        stiffness_constraint = jax.jit(jax.value_and_grad(stiffness_constraint_fn, argnums=0))

    local_volume_constraint = None
    lv_active = float(recipe.local_volume_min) > 0.0
    if lv_active:
        lv_min_v = jnp.asarray(recipe.local_volume_min, dtype=DTYPE)
        eta_lv = jnp.asarray(eta, dtype=DTYPE)
        pnorm = float(recipe.local_volume_pnorm)

        def local_volume_constraint_fn(z, beta_value):
            rho = solver.physical_density(z, beta=beta_value, eta=eta_lv)
            return lv_min_v - local_volume_min_aggregate(solver, rho, pnorm)

        local_volume_constraint = jax.jit(jax.value_and_grad(local_volume_constraint_fn, argnums=0))

    rng_key = jax.random.PRNGKey(int(recipe.optimization_seed))
    batch_key = rng_key
    history: list = []
    beta = float(recipe.beta_start)
    last_raise = 0
    stage_infeasible = 0
    backoffs = 0
    convergence_count = 0
    mma_state = None
    start = 1
    termination = "max_iterations"
    validation_every = max(int(recipe.validation_every), 1)
    gated = recipe.beta_schedule == "gated"
    gray_limit = (float(recipe.convergence_gray_tol) if float(recipe.convergence_gray_tol) >= 0.0
                  else float(recipe.gate_gray_target))
    checkpoint = None
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = output_dir / "checkpoint.npz"
        if resume and checkpoint.exists():
            ck = _read_checkpoint(checkpoint)
            x = solver.apply_masks(jnp.asarray(ck["x"], dtype=DTYPE), solid_mask, void_mask)
            beta = float(ck["beta"])
            start = int(ck["iteration"]) + 1
            rng_key = jnp.asarray(ck["rng_key"], dtype=jnp.uint32)
            batch_key = jnp.asarray(ck["batch_key"], dtype=jnp.uint32)
            last_raise, stage_infeasible = int(ck["last_raise"]), int(ck["stage_infeasible"])
            backoffs, convergence_count = int(ck["backoffs"]), int(ck["convergence_count"])
            keys = [str(k) for k in ck["mma_keys"]]
            mma_state = {k: jnp.asarray(ck[f"mma_{k}"], dtype=DTYPE) for k in keys} or None
            hist_path = output_dir / "history.json"
            if hist_path.exists():
                history = [r for r in json.loads(hist_path.read_text()) if int(r["iteration"]) < start]

    for it in range(start, maxit + 1):
        t_start = time.time()
        beta_v = jnp.asarray(beta, dtype=DTYPE)
        validation_due = it == 1 or it == maxit or it % validation_every == 0 or not recipe.resample
        if recipe.resample:
            rng_key, batch_key = jax.random.split(rng_key)
            (batch_total, batch_aux), raw_grad = batch_value_and_grad(x, batch_key, beta_v)
        else:
            (batch_total, batch_aux), raw_grad = batch_value_and_grad(x, beta_v)

        volume_grad = solver.physical_volume_gradient(x, beta=beta_v, eta=eta)
        sanitized_grad = jnp.where(jnp.isfinite(raw_grad), raw_grad, 0.0)
        constraint_values = [solver.physical_volume(x, beta=beta_v, eta=jnp.asarray(eta, dtype=DTYPE)) - volfrac]
        constraint_grads = [volume_grad]
        if stiffness_constraint is not None:
            value, grad = stiffness_constraint(x, beta_v)
            constraint_values.append(value)
            constraint_grads.append(grad)
        if local_volume_constraint is not None:
            value, grad = local_volume_constraint(x, beta_v)
            constraint_values.append(value)
            constraint_grads.append(grad)
        constraints = jnp.stack([jnp.asarray(v, dtype=DTYPE) for v in constraint_values])
        constraint_grads = jnp.stack([jnp.where(jnp.isfinite(g), g, 0.0) for g in constraint_grads], axis=0)
        x_next, mma_lambda, _, mma_state = mma_step(
            solver, x, sanitized_grad, constraints, constraint_grads, solid_mask, void_mask, beta, eta,
            recipe.move_limit, mma_state, volfrac, recipe.asymptote_width, recipe.asymptote_increase,
            recipe.asymptote_decrease, recipe.dual_iterations, recipe.dual_step, recipe.dual_max)

        # Constraint state used by the continuation gate. On validation iterations it is evaluated at x_next on the
        # monitor set; otherwise the local-volume shortfall comes from the batch evaluation at x (as in the runs
        # of the paper), while volume and stiffness are always evaluated at x_next.
        validation = None
        if validation_due:
            _, validation_aux = monitor_value(x_next, beta_v)
            validation = as_float_dict(validation_aux)
            lv_source = validation
        else:
            lv_source = batch_aux
        rho_current = solver.physical_density(x, beta=beta_v, eta=eta)
        rho_next = solver.physical_density(x_next, beta=beta_v, eta=eta)
        rho_update_linf = float(jnp.max(jnp.abs(jnp.where(active_mask, rho_next - rho_current, 0.0))))
        stiffness_feasible = True
        stiffness_ratio = None
        if uses_stiffness_floor(settings):
            st = stiffness_terms(solver, x_next, beta_v, settings)
            stiffness_feasible = bool(np.asarray(jax.device_get(st["stiffness_feasible"])).item())
            stiffness_ratio = float(st["stiffness_ratio"])
        density_row = _density_diagnostics(solver, x_next, beta, eta)
        finite_fraction = float(jnp.mean(jnp.isfinite(raw_grad).astype(DTYPE)))
        update_linf = float(jnp.max(jnp.abs(x_next - x)))
        volume_error = float(jnp.mean(rho_next) - volfrac)
        lv_shortfall = float(lv_source.get("local_volume_min_shortfall", 0.0)) if lv_active else 0.0

        stage_age = it - last_raise
        finite_ok = finite_fraction > 0.999
        slope_ok = density_row["projection_slope_tiny_frac"] <= recipe.slope_cap
        volume_ok = abs(volume_error) <= float(recipe.gate_volume_tol)
        stiffness_ok = (not recipe.gate_require_stiffness) or float(recipe.stiffness_target) <= 0.0 or stiffness_feasible
        lv_ok = (not lv_active) or lv_shortfall <= 1.0e-3
        gray_needs_raise = (float(recipe.gate_gray_target) <= 0.0
                            or density_row["physical_rho_gray_frac"] > float(recipe.gate_gray_target))
        min_ok = stage_age >= max(int(recipe.gate_min_iterations), 1)
        timeout = (int(recipe.gate_max_iterations) > 0
                   and stage_age >= max(int(recipe.gate_max_iterations), int(recipe.gate_min_iterations), 1))
        stable = update_linf <= float(recipe.gate_change_tol)
        beta_next, action = beta, "hold"
        if gated:
            failures = [name for name, ok in (("grad", finite_ok), ("stiffness", stiffness_ok),
                                              ("local_volume", lv_ok), ("volume", volume_ok), ("slope", slope_ok),
                                              ("gray_ok", gray_needs_raise), ("min_iter", min_ok),
                                              ("change", stable or timeout)) if not ok]
            reason = "ok" if not failures else ",".join(failures)
            consider_raise = not failures and beta < float(recipe.beta_max)
        else:
            # fixed-interval schedule: consider a raise every beta_interval iterations
            reason = "interval"
            consider_raise = (int(recipe.beta_interval) > 0 and it % int(recipe.beta_interval) == 0 and finite_ok
                              and beta < float(recipe.beta_max))
        if consider_raise:
            candidate_beta = min(float(recipe.beta_max), beta * float(recipe.beta_factor))
            candidate_density = _density_diagnostics(solver, x_next, candidate_beta, eta)
            preview_ok = True
            if lv_active:
                # sharpening can break the local-volume bound discontinuously (thin grey films vanish); refuse raises
                # that would enter infeasibility instead of annealing out of it later
                rho_candidate = solver.physical_density(x_next, beta=jnp.asarray(candidate_beta, dtype=DTYPE),
                                                        eta=jnp.asarray(eta, dtype=DTYPE))
                cand_min = local_volume_min_aggregate(solver, rho_candidate, float(recipe.local_volume_pnorm))
                cand_shortfall = max(0.0, float(recipe.local_volume_min) - float(cand_min))
                preview_ok = cand_shortfall <= float(recipe.local_volume_preview_tol)
                if not preview_ok:
                    reason = f"candidate_lv_shortfall={cand_shortfall:.4f}"
            if not preview_ok:
                action = "cap_local_volume"
            elif candidate_density["projection_slope_tiny_frac"] <= recipe.slope_cap:
                beta_next, action, last_raise = candidate_beta, "raise", it
            else:
                action = "cap_slope"
                reason = f"candidate_slope={candidate_density['projection_slope_tiny_frac']:.3f}"
        # anneal on infeasibility: step beta back down if a raise left the constraints infeasible for a full stage
        stage_feasible = finite_ok and volume_ok and stiffness_ok and lv_ok
        stage_infeasible = stage_infeasible + 1 if (gated and not stage_feasible) else 0
        if (gated and action == "hold" and stage_infeasible >= max(int(recipe.gate_max_iterations), 1)
                and beta > float(recipe.beta_start) + 1e-12):
            beta_next = max(beta / float(recipe.beta_factor), float(recipe.beta_start))
            action, reason, last_raise = "lower", f"backoff_infeasible(count={stage_infeasible})", it
            stage_infeasible = 0
            backoffs += 1
        convergence_enabled = bool(recipe.convergence_stop) and float(recipe.convergence_change_tol) > 0.0
        convergence_candidate = (
            convergence_enabled
            and it >= max(int(recipe.convergence_min_iterations), 0)
            and ((not recipe.convergence_require_beta_max) or beta >= float(recipe.beta_max) - 1.0e-12)
            and (gray_limit <= 0.0 or density_row["physical_rho_gray_frac"] <= gray_limit)
            and rho_update_linf <= float(recipe.convergence_change_tol)
            and stage_feasible
            and action in ("hold", "cap_slope", "cap_local_volume")
        )
        convergence_count = convergence_count + 1 if convergence_candidate else 0
        should_stop = convergence_enabled and convergence_count >= max(int(recipe.convergence_patience), 1)

        batch = as_float_dict({k: batch_aux[k] for k in ("batch_loss", "objective_loss", "mean_objective",
                                                         "gray_penalty", "physical_volume") if k in batch_aux})
        row = {
            "iteration": it, "beta": beta, "beta_next": beta_next, "beta_action": action, "gate": reason,
            "loss": float(batch_total), "batch_loss": batch.get("batch_loss"),
            "batch_mean_objective": batch.get("mean_objective"),
            "batch_sample_objective": as_float_dict({"v": batch_aux["sample_objective"]})["v"]
            if "sample_objective" in batch_aux else None,
            "volume": float(jnp.mean(rho_next)), "volume_error": volume_error,
            "gray_fraction": density_row["physical_rho_gray_frac"],
            "projection_slope_tiny_frac": density_row["projection_slope_tiny_frac"],
            "update_linf": update_linf, "density_update_linf": rho_update_linf,
            "gradient_finite_fraction": finite_fraction, "mma_lambda": mma_lambda,
            "local_volume_shortfall": lv_shortfall, "stiffness_ratio": stiffness_ratio,
            "stage_infeasible": stage_infeasible, "beta_backoffs": backoffs, "convergence_count": convergence_count,
            "validation": validation, "seconds": time.time() - t_start,
        }
        history.append(row)
        if progress is not None:
            progress(row)
        x, beta = x_next, beta_next
        if checkpoint is not None:
            _save_checkpoint(checkpoint, {
                "x": x, "beta": np.float64(beta), "iteration": np.int64(it), "rng_key": rng_key,
                "batch_key": batch_key, "last_raise": np.int64(last_raise),
                "stage_infeasible": np.int64(stage_infeasible), "backoffs": np.int64(backoffs),
                "convergence_count": np.int64(convergence_count)}, mma_state, history)
        if should_stop:
            termination = "converged"
            break

    optimized_beta = float(beta)
    if float(recipe.final_projection_beta) > 0.0 and float(recipe.final_projection_beta) > optimized_beta:
        beta = float(recipe.final_projection_beta)
        x = solver.project_physical_volume(x, solid_mask, void_mask, beta=jnp.asarray(beta, dtype=DTYPE),
                                           eta=jnp.asarray(eta, dtype=DTYPE), volfrac=volfrac)
    rho = solver.physical_density(x, beta=jnp.asarray(beta, dtype=DTYPE), eta=jnp.asarray(eta, dtype=DTYPE))
    return OptimizationResult(
        x=np.asarray(jax.device_get(x)), beta=float(beta), optimized_beta=optimized_beta,
        physical_density=np.asarray(jax.device_get(rho)), history=history, termination=termination,
        objective_scale=float(scale), recipe=recipe,
        solid_mask=np.asarray(jax.device_get(solid_mask)), void_mask=np.asarray(jax.device_get(void_mask)),
    )
