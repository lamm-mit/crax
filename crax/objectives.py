"""Response metrics, risk measures and the optimization losses.

Metrics (SI Section S4, Table S5) derive from the reaction history ``R_n`` at amplitudes ``e_n`` (``R_0 = 0``):
absorbed work ``W = sum (|R_n| + |R_{n-1}|) / 2 * de``, peak ``max |R_n|``, and a smooth damage-onset measure on the
material-weighted mean damage. The optimization loss of one realization is ``-objective / scale``; a batch of
realizations is reduced by ``CVaR_alpha`` (mean of the ``ceil(alpha n)`` largest losses), and design regularizers
(grey penalty, local-volume minimum, load-path connectivity) are added. A stiffness floor can gate the loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import load_direction
from .differentiation import clip01, clip_bounds, positive_part, smooth_objective_max
from .disorder import sample
from .mesh import DTYPE
from .solver import trapz_from_zero

RANDOM_ANGLE_FOLD = 0x6d6c6f61   # fold-in constant of the per-realization load-angle stream


def stable_std(values, eps=1e-24):
    values = jnp.asarray(values, dtype=DTYPE)
    centered = values - jnp.mean(values)
    return jnp.sqrt(jnp.mean(centered * centered) + jnp.asarray(eps, dtype=DTYPE))


def response_metrics(response, onset_threshold=0.02, onset_temperature=0.005,
                     objective_smoothing="straight-through", peak_temperature=0.05):
    """Scalar metrics of one load history (a response dict of ``forward_sample``).

    ``peak_load_objective`` is the straight-through smooth maximum used as the peak objective; its forward value is
    the hard peak. The onset metrics use the survival function ``s = sigmoid((threshold - <D - D_0>_+) / temperature)``
    of the material-weighted mean damage ``D``: onset strain ``sum de s``, post-onset work ``sum R de (1 - s)``.
    """
    work = trapz_from_zero(jnp.abs(response["reactions"]), response["displacements"])
    reaction_history = jnp.abs(response["reactions"])
    peak = response["peak_reaction"]
    peak_objective = smooth_objective_max(reaction_history, temperature=peak_temperature, mode=objective_smoothing)
    physical_volume = jnp.maximum(jnp.mean(response["rho"]), 1e-12)
    damage_history = response["material_weighted_mean_damage"]
    damage_growth = positive_part(damage_history - damage_history[0], onset_temperature, objective_smoothing)

    displacements = jnp.concatenate([jnp.zeros(1, dtype=DTYPE), response["displacements"]])
    reactions = jnp.concatenate([jnp.zeros(1, dtype=DTYPE), reaction_history])
    growth = jnp.concatenate([jnp.zeros(1, dtype=DTYPE), damage_growth])
    threshold = jnp.asarray(onset_threshold, dtype=DTYPE)
    temperature = jnp.maximum(jnp.asarray(onset_temperature, dtype=DTYPE), 1e-12)
    survival = jax.nn.sigmoid((threshold - growth) / temperature)

    du = displacements[1:] - displacements[:-1]
    reaction_mid = 0.5 * (reactions[1:] + reactions[:-1])
    survival_mid = 0.5 * (survival[1:] + survival[:-1])
    onset_load_values = reactions * survival
    return {
        "work": work,
        "specific_work": work / physical_volume,
        "peak_load": peak,
        "peak_load_objective": peak_objective,
        "damage": damage_history[-1],
        "max_damage": response["max_damage"][-1],
        "damage_growth": damage_growth[-1],
        "damage_onset_displacement": jnp.sum(du * survival_mid),
        "damage_onset_load": jnp.max(onset_load_values),
        "pre_damage_work": jnp.sum(reaction_mid * du * survival_mid),
        "post_damage_work": jnp.sum(reaction_mid * du * (1.0 - survival_mid)),
        "physical_volume": physical_volume,
    }


def objective_value(metrics, objective):
    """Objective of one realization: ``work`` or the smooth ``peak_load``."""
    if objective == "work":
        return metrics["work"]
    if objective == "peak_load":
        return metrics["peak_load_objective"]
    raise ValueError(f"objective {objective!r} is not a fracture-history objective")


def cvar_tail_count(fraction: float, n: int) -> int:
    """Number of worst losses averaged by ``CVaR_fraction`` over ``n`` losses (at least one)."""
    frac = min(max(float(fraction), 1.0 / max(int(n), 1)), 1.0)
    return max(1, int(math.ceil(frac * int(n))))


def cvar(losses, tail_count: int):
    """Mean of the ``tail_count`` largest losses (the batch CVaR of the paper)."""
    values, _ = jax.lax.top_k(losses, int(tail_count))
    return jnp.mean(values)


@dataclass(frozen=True)
class LossSettings:
    """Everything a loss function closes over (built by the optimizer from a :class:`~crax.config.Recipe`)."""

    objective: str = "work"
    objective_scale: float = 1.0
    volume_fraction: float = 0.35
    cvar_fraction: float = 0.5
    gray_weight: float = 0.04
    local_volume_min: float = 0.0
    local_volume_weight: float = 20.0
    local_volume_pnorm: float = 16.0
    connectivity_weight: float = 0.0
    connectivity_target: float = 0.8
    connectivity_iterations: int = 24
    connectivity_power: float = 4.0
    stiffness_target: float = 0.0
    stiffness_reference: float = 0.0
    stiffness_tolerance: float = 1e-4
    objective_smoothing: str = "straight-through"
    peak_temperature: float = 0.05
    onset_threshold: float = 0.02
    onset_temperature: float = 0.005
    load_mode: str = "fixed"
    load_cases: Optional[tuple] = None


# ---------------------------------------------------------------------------------------------------------------
# Design regularizers
# ---------------------------------------------------------------------------------------------------------------
def local_volume_min_aggregate(solver, rho, pnorm):
    """Smooth minimum (negative-exponent p-norm) of the disk-averaged density (Wu, Aage, Westermann and Sigmund 2018).

    The averaged field is floored at ``xmin`` with a straight-through clip (temperature ``1e-2``), so the reciprocal
    stays bounded in void neighbourhoods while the backward pass still sees the floor region.
    """
    rho_local = solver.local_volume_average(rho)
    p = jnp.asarray(pnorm, dtype=DTYPE)
    clipped = clip_bounds(rho_local, solver.xmin, 1.0, 1e-2, mode="straight-through")
    return jnp.mean(clipped ** (-p)) ** (-1.0 / p)


def soft_connectivity_score(solver, x, beta, eta, iterations=24, power=2.0):
    """Soft probability that material connects the bottom row to the top row (finite specimens).

    Returns ``(mean reach of the top row, mean reach)`` of a soft flood fill seeded on the bottom row.
    """
    tau, mode = solver.damage_ste_tau, solver.primitive_mode
    rho = solver.physical_density(x, beta=beta, eta=eta)
    rho_path = clip_bounds(rho, solver.xmin, 1.0, tau, mode) ** jnp.asarray(power, dtype=DTYPE)
    reach0 = jnp.zeros_like(rho_path).at[0, :].set(rho_path[0, :])

    def soft_union(fields):
        blocked = jnp.prod(clip01(1.0 - fields, tau, mode), axis=0)
        return 1.0 - blocked

    def body(_, reach):
        up = jnp.pad(reach[:-1, :], ((1, 0), (0, 0)))
        down = jnp.pad(reach[1:, :], ((0, 1), (0, 0)))
        left = jnp.pad(reach[:, :-1], ((0, 0), (1, 0)))
        right = jnp.pad(reach[:, 1:], ((0, 0), (0, 1)))
        reachable_neighbors = soft_union(jnp.stack([reach, up, down, left, right]))
        return rho_path * reachable_neighbors

    reach = jax.lax.fori_loop(0, max(int(iterations), 1), body, reach0)
    return jnp.mean(reach[-1, :]), jnp.mean(reach)


def regularizer_terms(solver, x, beta, settings: LossSettings):
    """Grey, volume, local-volume and connectivity terms shared by every loss."""
    tau, mode = solver.damage_ste_tau, solver.primitive_mode
    rho_mid = solver.physical_density(x, beta=beta, eta=solver.eta_intermediate)
    physical_volume = jnp.mean(rho_mid)
    terms = {
        "gray_penalty": 4.0 * jnp.mean(rho_mid * (1.0 - rho_mid)),
        "physical_volume": physical_volume,
        "physical_volume_error": physical_volume - settings.volume_fraction,
    }
    if float(settings.local_volume_min) > 0.0:
        min_aggregate = local_volume_min_aggregate(solver, rho_mid, float(settings.local_volume_pnorm))
        shortfall = positive_part(jnp.asarray(settings.local_volume_min, dtype=DTYPE) - min_aggregate, tau, mode)
        terms.update(local_volume_min_aggregate=min_aggregate, local_volume_min_shortfall=shortfall,
                     local_volume_penalty=shortfall**2)
    if float(settings.connectivity_weight) != 0.0:
        connectivity, reachable_mass = soft_connectivity_score(
            solver, x, beta, solver.eta_intermediate, int(settings.connectivity_iterations),
            settings.connectivity_power)
        shortfall = positive_part(jnp.asarray(settings.connectivity_target, dtype=DTYPE) - connectivity, tau, mode)
        terms.update(soft_connectivity=connectivity, soft_reachable_mass=reachable_mass,
                     connectivity_shortfall=shortfall, connectivity_penalty=shortfall**2)
    return terms


def _regularized(ensemble_loss, terms, settings: LossSettings):
    loss = ensemble_loss + jnp.asarray(settings.gray_weight, dtype=DTYPE) * terms["gray_penalty"]
    if "connectivity_penalty" in terms:
        loss = loss + jnp.asarray(settings.connectivity_weight, dtype=DTYPE) * terms["connectivity_penalty"]
    if "local_volume_penalty" in terms:
        loss = loss + jnp.asarray(settings.local_volume_weight, dtype=DTYPE) * terms["local_volume_penalty"]
    return loss


def stiffness_terms(solver, x, beta, settings: LossSettings):
    """Pre-damage stiffness ratio ``K / K_ref`` and its shortfall below the floor ``stiffness_target``."""
    stiffness = solver.pre_damage_stiffness(x, beta=beta, eta=solver.eta_intermediate)
    ratio = stiffness / jnp.maximum(jnp.asarray(settings.stiffness_reference, dtype=DTYPE), 1e-18)
    shortfall = positive_part(jnp.asarray(settings.stiffness_target, dtype=DTYPE) - ratio,
                              solver.damage_ste_tau, solver.primitive_mode)
    return {
        "stiffness": stiffness,
        "stiffness_ratio": ratio,
        "stiffness_shortfall": shortfall,
        "stiffness_feasible": shortfall <= jnp.asarray(settings.stiffness_tolerance, dtype=DTYPE),
    }


def uses_stiffness_floor(settings: LossSettings) -> bool:
    return (settings.objective != "stiffness" and float(settings.stiffness_target) > 0.0
            and float(settings.stiffness_reference) > 0.0)


# ---------------------------------------------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------------------------------------------
def _sample_loss(solver, x, strength_multiplier, toughness_multiplier, beta, eta, settings, macro_voigt=None):
    if macro_voigt is None:
        response = solver.forward_sample(x, strength_multiplier, toughness_multiplier, beta=beta, eta=eta)
    else:
        response = solver.forward_sample(x, strength_multiplier, toughness_multiplier, beta=beta, eta=eta,
                                         macro_voigt=macro_voigt)
    metrics = response_metrics(response, settings.onset_threshold, settings.onset_temperature,
                               settings.objective_smoothing, settings.peak_temperature)
    value = objective_value(metrics, settings.objective)
    loss = -value / jnp.maximum(jnp.asarray(settings.objective_scale, dtype=DTYPE), 1e-12)
    return (loss, value, metrics["work"], metrics["peak_load"], metrics["damage"], metrics["max_damage"],
            metrics["damage_onset_displacement"], metrics["post_damage_work"])


_SAMPLE_KEYS = ("sample_losses", "sample_objective", "sample_work", "sample_peak_reaction", "sample_mean_damage",
                "sample_max_damage", "sample_damage_onset_displacement", "sample_post_damage_work")


def fracture_loss(solver, x, beta, strength_samples, toughness_samples, settings: LossSettings,
                  tail_count: int, aggregation: str = "cvar", macro_voigts=None, stiffness_gate: bool = True):
    """Batch loss of a fracture objective and its diagnostics.

    ``aggregation`` is ``"cvar"`` (the paper) or ``"mean"``. With ``stiffness_gate`` and an active stiffness floor,
    the loss is replaced by the squared stiffness shortfall while the floor is violated (the MMA optimizer instead
    passes the floor as a constraint and calls this with ``stiffness_gate=False``).
    """
    eta = jnp.asarray(solver.eta_intermediate, dtype=DTYPE)

    def one_sample(strength_multiplier, toughness_multiplier, macro_voigt=None):
        return _sample_loss(solver, x, strength_multiplier, toughness_multiplier, beta, eta, settings, macro_voigt)

    if macro_voigts is None:
        metrics = jax.vmap(one_sample, in_axes=(0, 0), out_axes=0)(strength_samples, toughness_samples)
    else:
        metrics = jax.vmap(one_sample, in_axes=(0, 0, 0), out_axes=0)(strength_samples, toughness_samples,
                                                                     macro_voigts)
    losses = metrics[0]
    if aggregation == "cvar":
        batch_loss = cvar(losses, tail_count)
    elif aggregation == "mean":
        batch_loss = jnp.mean(losses)
    else:
        raise ValueError(f"unknown aggregation {aggregation!r}")
    terms = regularizer_terms(solver, x, beta, settings)
    objective_loss = _regularized(batch_loss, terms, settings)
    aux = dict(zip(_SAMPLE_KEYS, metrics))
    aux.update(terms)
    aux.update({
        "batch_loss": batch_loss,
        "objective_loss": objective_loss,
        "mean_objective": jnp.mean(metrics[1]),
        "mean_work": jnp.mean(metrics[2]),
        "std_work": stable_std(metrics[2]),
        "mean_peak_reaction": jnp.mean(metrics[3]),
        "mean_damage": jnp.mean(metrics[4]),
        "worst_index": jnp.argmax(losses),
    })
    total_loss = objective_loss
    if stiffness_gate and uses_stiffness_floor(settings):
        st = stiffness_terms(solver, x, beta, settings)
        total_loss = jnp.where(st["stiffness_shortfall"] > jnp.asarray(settings.stiffness_tolerance, dtype=DTYPE),
                               st["stiffness_shortfall"] ** 2, objective_loss)
        aux.update(st)
    return total_loss, aux


def stiffness_loss(solver, x, beta, settings: LossSettings, case_voigts=None):
    """Loss ``-K / K_ref`` of the deterministic stiffness objective (worst case over ``case_voigts`` if given)."""
    eta = jnp.asarray(solver.eta_intermediate, dtype=DTYPE)
    if case_voigts is None:
        stiffness = solver.pre_damage_stiffness(x, beta=beta, eta=eta)
    else:
        # isotropic stiffness objective: maximize the worst homogenized modulus over the load cases
        case_vals = jnp.stack([solver.pre_damage_stiffness(x, beta=beta, eta=eta, macro_voigt=case_voigts[k])
                               for k in range(int(case_voigts.shape[0]))])
        stiffness = jnp.min(case_vals)
    batch_loss = -stiffness / jnp.maximum(jnp.asarray(settings.objective_scale, dtype=DTYPE), 1e-12)
    terms = regularizer_terms(solver, x, beta, settings)
    objective_loss = _regularized(batch_loss, terms, settings)
    aux = dict(terms)
    aux.update({"batch_loss": batch_loss, "objective_loss": objective_loss, "stiffness": stiffness,
                "stiffness_ratio": stiffness / jnp.maximum(jnp.asarray(settings.objective_scale, dtype=DTYPE), 1e-18),
                "mean_objective": stiffness})
    return objective_loss, aux


def load_case_voigts(settings: LossSettings):
    if settings.load_mode == "preset_worst" and settings.load_cases:
        return jnp.stack([jnp.asarray(load_direction(c), dtype=DTYPE) for c in settings.load_cases])
    return None


def make_fixed_batch_loss(solver, samples, settings: LossSettings, with_grad=True, stiffness_gate=True):
    """Loss ``(x, beta) -> (loss, aux)`` on fixed realizations (the monitor set), jitted, optionally with grad."""
    case_voigts = load_case_voigts(settings)
    strength_samples = samples["strength_multiplier"]
    toughness_samples = samples["toughness_multiplier"]
    tail = cvar_tail_count(settings.cvar_fraction, int(strength_samples.shape[0]))

    def loss_fn(x, beta):
        if settings.objective == "stiffness":
            return stiffness_loss(solver, x, beta, settings, case_voigts)
        return fracture_loss(solver, x, beta, strength_samples, toughness_samples, settings, tail,
                             stiffness_gate=stiffness_gate)

    if with_grad:
        return jax.jit(jax.value_and_grad(loss_fn, argnums=0, has_aux=True))
    return jax.jit(loss_fn)


def make_resampled_batch_loss(solver, settings: LossSettings, disorder, batch_size: int, basis=None,
                              with_grad=True, stiffness_gate=True, sequential=False):
    """Loss ``(x, key, beta) -> (loss, aux)`` on ``batch_size`` fresh realizations drawn from ``key``.

    ``load_mode="random_angle"`` attaches one uniaxial direction ``theta ~ U(0, pi)`` per realization;
    ``"preset_worst"`` evaluates every realization under every load case and pools the losses (batch B -> B K).

    ``sequential=True`` (with gradients, CVaR, more than one realization) differentiates the realizations one at a
    time instead of in one vectorized pass, so the reverse pass stores the tape of a single realization. The batch
    CVaR is the mean of the worst ``k`` per-realization losses and its gradient the mean of their gradients; the
    regularizers do not depend on the realization, so the result equals the vectorized one up to rounding amplified by
    the conjugate-gradient tolerance (relative differences of a few ``1e-9``). Same realizations as the vectorized
    path.
    """
    batch_size = int(batch_size)
    case_voigts = load_case_voigts(settings)
    n_cases = 1 if case_voigts is None else int(case_voigts.shape[0])
    tail = cvar_tail_count(settings.cvar_fraction, batch_size * n_cases)
    load_mode = settings.load_mode

    def augment(samples, key):
        strength = samples["strength_multiplier"]
        toughness = samples["toughness_multiplier"]
        if load_mode == "fixed":
            return strength, toughness, None
        if load_mode == "random_angle":
            theta = jax.random.uniform(jax.random.fold_in(key, RANDOM_ANGLE_FOLD), (batch_size,),
                                       dtype=DTYPE, minval=0.0, maxval=jnp.pi)
            ct, st = jnp.cos(theta), jnp.sin(theta)
            return strength, toughness, jnp.stack([ct * ct, st * st, 2.0 * st * ct], axis=1)
        strength = jnp.repeat(strength, n_cases, axis=0)
        toughness = jnp.repeat(toughness, n_cases, axis=0)
        return strength, toughness, jnp.tile(case_voigts, (batch_size, 1))

    def loss_fn(x, key, beta):
        if settings.objective == "stiffness":
            return stiffness_loss(solver, x, beta, settings, case_voigts)
        samples = sample(solver, batch_size, key, disorder, basis)
        strength, toughness, voigts = augment(samples, key)
        return fracture_loss(solver, x, beta, strength, toughness, settings, tail, macro_voigts=voigts,
                             stiffness_gate=stiffness_gate)

    if with_grad and sequential and batch_size * n_cases > 1 and settings.objective != "stiffness":
        return _sequential_cvar(solver, settings, disorder, batch_size, basis, augment, tail, stiffness_gate,
                                load_mode != "fixed")
    if with_grad:
        return jax.jit(jax.value_and_grad(loss_fn, argnums=0, has_aux=True))
    return jax.jit(loss_fn)


def _sequential_cvar(solver, settings, disorder, batch_size, basis, augment, tail_count, stiffness_gate, with_voigts):
    """Batch-CVaR value and gradient accumulated one realization at a time (see :func:`make_resampled_batch_loss`).

    Each realization's loss is the CVaR of a batch of one (``top_k`` of one), which equals its mean and compiles to
    the same arithmetic as the original sequential accumulator.
    """
    if with_voigts:
        single = jax.jit(jax.value_and_grad(
            lambda xd, s, t, v, beta_v: fracture_loss(solver, xd, beta_v, s, t, settings, 1, aggregation="cvar",
                                                      macro_voigts=v, stiffness_gate=stiffness_gate),
            argnums=0, has_aux=True))
    else:
        single = jax.jit(jax.value_and_grad(
            lambda xd, s, t, beta_v: fracture_loss(solver, xd, beta_v, s, t, settings, 1, aggregation="cvar",
                                                   stiffness_gate=stiffness_gate),
            argnums=0, has_aux=True))

    def value_and_grad(x, key, beta):
        samples = sample(solver, batch_size, key, disorder, basis)
        strength, toughness, voigts = augment(samples, key)
        n = int(strength.shape[0])
        if with_voigts:
            outs = [single(x, strength[j:j + 1], toughness[j:j + 1], voigts[j:j + 1], beta) for j in range(n)]
        else:
            outs = [single(x, strength[j:j + 1], toughness[j:j + 1], beta) for j in range(n)]
        losses = jnp.stack([o[0][0] for o in outs])
        _, tail = jax.lax.top_k(losses, int(tail_count))
        tail = [int(j) for j in np.asarray(jax.device_get(tail))]
        loss = jnp.mean(jnp.stack([losses[j] for j in tail]))
        grad = sum(outs[j][1] for j in tail) / float(tail_count)
        first = outs[tail[0]][0][1]
        aux = dict(first)
        for key_ in _SAMPLE_KEYS:
            aux[key_] = jnp.concatenate([o[0][1][key_] for o in outs])
        regularization = first["objective_loss"] - first["batch_loss"]
        aux.update({
            "batch_loss": loss - regularization,
            "objective_loss": loss,
            "mean_objective": jnp.mean(aux["sample_objective"]),
            "mean_work": jnp.mean(aux["sample_work"]),
            "std_work": stable_std(aux["sample_work"]),
            "mean_peak_reaction": jnp.mean(aux["sample_peak_reaction"]),
            "mean_damage": jnp.mean(aux["sample_mean_damage"]),
            "worst_index": jnp.argmax(losses),
            "cvar_tail_indices": jnp.asarray(tail, dtype=jnp.int32),
        })
        return (loss, aux), grad

    return value_and_grad


def objective_scale(solver, x, samples, settings: LossSettings, solid_mask=None, void_mask=None,
                    beta_start: float = 1.0) -> float:
    """Normalization ``W_ref`` of the loss: the objective of ``samples`` at the initial design.

    Fracture objectives evaluate the realizations at ``beta = 1`` (work: mean work; peak: mean smooth peak, at least
    ``work / amplitude``). The stiffness objective uses the modulus of the fully solid (masked) design at
    ``beta_start``.
    """
    if settings.objective == "stiffness":
        x_ref = jnp.ones_like(x) if solid_mask is None else solver.apply_masks(jnp.ones_like(x), solid_mask, void_mask)
        return float(jnp.maximum(solver.pre_damage_stiffness(
            x_ref, beta=jnp.asarray(beta_start, dtype=DTYPE),
            eta=jnp.asarray(solver.eta_intermediate, dtype=DTYPE)), 1e-12))
    works, peaks = [], []
    for index in range(int(samples["strength_multiplier"].shape[0])):
        response = solver.forward_sample(x, samples["strength_multiplier"][index],
                                         samples["toughness_multiplier"][index])
        metrics = response_metrics(response, settings.onset_threshold, settings.onset_temperature,
                                   settings.objective_smoothing, settings.peak_temperature)
        works.append(metrics["work"])
        peaks.append(metrics["peak_load_objective"])
    work_scale = float(jnp.maximum(jnp.mean(jnp.stack(works)), 1e-12))
    if settings.objective == "work":
        return work_scale
    return float(jnp.maximum(jnp.mean(jnp.stack(peaks)), work_scale / max(solver.max_uy, 1e-12)))


def as_float_dict(aux) -> dict:
    """Host copy of a loss aux dict (scalars as floats, vectors as lists)."""
    out = {}
    for key, value in aux.items():
        arr = np.asarray(jax.device_get(value))
        out[key] = arr.item() if arr.ndim == 0 else arr.tolist()
    return out
