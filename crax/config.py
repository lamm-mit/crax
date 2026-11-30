"""Typed configuration of simulations, optimizations and the certification protocol.

All lengths are in cell widths ``L`` (the unit cell is ``(0, 1)^2``), stresses in the code stress unit of the
material (the production material has ``E = 210``, ``f_t = 0.32``), fracture energy in stress x length. Defaults are
the paper's production values (SI Table S1). Every dataclass is frozen and can be written to and read from JSON with
:func:`to_dict` / :func:`from_dict`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple, Union

DIFFERENTIATION_MODES = ("straight-through", "exact-adjoint")
OBJECTIVES = ("work", "peak_load", "stiffness")
LOAD_MODES = ("fixed", "random_angle", "preset_worst")
BETA_SCHEDULES = ("gated", "interval")

#: Voigt load directions ``(exx, eyy, gxy)`` (engineering shear) addressable by name.
DIRECTION_PRESETS = {
    "uniaxial_x": (1.0, 0.0, 0.0),
    "uniaxial_y": (0.0, 1.0, 0.0),
    "shear": (0.0, 0.0, 1.0),
    "biaxial": (1.0, 1.0, 0.0),
}


def load_direction(spec: Union[str, float, int, Tuple[float, float, float]] = "uniaxial_x",
                   decimals: Optional[int] = None) -> Tuple[float, float, float]:
    """Voigt direction ``(exx, eyy, gxy)`` of a macroscopic strain.

    ``spec`` is a preset name (:data:`DIRECTION_PRESETS`), an ``"exx,eyy,gxy"`` string, a 3-tuple, or an angle in
    degrees from the cell x axis, which gives the rotated uniaxial strain ``(cos^2 phi, sin^2 phi, 2 sin phi cos phi)``
    (trace and norm 1 at every angle). ``decimals`` rounds an angle direction; the paper's 12-angle roses used
    directions rounded to 6 decimals (``decimals=6``), its optimization used unrounded directions.
    """
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        t = math.radians(float(spec))
        c, s = math.cos(t), math.sin(t)
        values = (c * c, s * s, 2.0 * s * c)
        if decimals is not None:
            values = tuple(float(f"{v:.{int(decimals)}f}") for v in values)
        return tuple(float(v) for v in values)
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text in DIRECTION_PRESETS:
            return DIRECTION_PRESETS[text]
        values = tuple(float(part) for part in text.split(","))
    else:
        values = tuple(float(v) for v in spec)
    if len(values) != 3 or not any(v != 0.0 for v in values):
        raise ValueError(f"load direction must be a preset {sorted(DIRECTION_PRESETS)}, an angle, or a nonzero "
                         f"'exx,eyy,gxy' triple; got {spec!r}")
    return values


@dataclass(frozen=True)
class Material:
    """Base material and SIMP interpolation floors.

    ``E`` (Young's modulus), ``nu`` (Poisson's ratio, plane strain), ``Gc`` (fracture energy) and ``ft`` (tensile
    strength) of the solid. The floors are fractions of the solid values reached at zero density: ``E_min = 1e-9 E``,
    ``G_min = 0.05 Gc``, ``f_min = 0.02 ft``. ``simp_exponent`` p interpolates all three as ``min + (max - min) rho^p``.
    The production material has ``l_ch = E Gc / ft^2 = 1.64`` cell widths; CRAX-MWOmega used ``Gc = 5.0176e-5``
    (``l_ch = 0.103``).
    """

    E: float = 210.0
    nu: float = 0.3
    Gc: float = 8.0e-4
    ft: float = 0.32
    E_min_ratio: float = 1e-9
    Gc_min_ratio: float = 0.05
    ft_min_ratio: float = 0.02
    simp_exponent: float = 3.0

    @property
    def characteristic_length(self) -> float:
        """Irwin length ``l_ch = E Gc / ft^2`` in cell widths."""
        return self.E * self.Gc / self.ft ** 2

    def plane_stress_equivalent(self) -> "Material":
        """Constants that make the plane-strain solver reproduce plane stress: ``E* = E (1 + 2 nu) / (1 + nu)^2``,
        ``nu* = nu / (1 + nu)`` (used for the Wu and Nguyen reproductions, SI Section S7.1)."""
        nu = self.nu
        return dataclasses.replace(self, E=self.E * (1.0 + 2.0 * nu) / (1.0 + nu) ** 2, nu=nu / (1.0 + nu))


@dataclass(frozen=True)
class Problem:
    """Domain, discretization and fracture model of one simulation.

    * ``nelx`` x ``nely`` square Q4 elements over a domain of width ``width`` (cell widths), so ``h = width / nelx``
      and the height is ``h * nely``. ``nely=None`` means a square grid.
    * ``specimen``: ``"periodic_cell"`` (torus, macroscopic strain loading; also supercells) or a finite specimen,
      see :data:`crax.specimens.SPECIMENS`.
    * ``phase_field_length``: the PF-CZM regularization length ``l`` in cell widths. It is a physical model parameter
      and is never derived from the mesh (paper: 0.025, i.e. 2.5 elements at 100 and 5 at 200).
    * ``residual_stiffness``: ``k_res`` added to the degradation (``1e-9``).
    * ``damage_newton_iterations``: projected Newton iterations of each damage solve (4).
    * ``differentiation``: ``"straight-through"`` (the optimization of the paper designs; the projected damage update
      is unrolled and only the backward passes of max/positive-part/clip are smoothed with temperature
      ``ste_temperature``) or ``"exact-adjoint"`` (projected update plus ``adjoint_polish_sweeps`` complementarity
      polish sweeps in the forward pass and the implicit adjoint in the backward pass). The polish changes forward
      work by about 0.1 %; certification uses the straight-through (unpolished) forward solve.
    * ``filter_radius`` (elements) and ``projection_threshold`` define the density filter and Heaviside projection
      of design variables; ``local_volume_radius`` (elements) the disk of the local-volume constraint.
    * ``grip_elements``: depth of the solid grip strips of finite specimens (elements).
    * ``remat_load_steps``: recompute each load step in the backward pass to save memory (used by CRAX-MWOmega). The
      recomputation can round differently from the forward pass; prefer smaller batches where memory allows.
    * ``cg_maxiter``: iteration cap of every conjugate-gradient solve (5000; the 2-million-element compact-tension
      specimens raise it).
    """

    nelx: int = 100
    nely: Optional[int] = None
    width: float = 1.0
    specimen: str = "periodic_cell"
    material: Material = field(default_factory=Material)
    phase_field_length: float = 0.025
    residual_stiffness: float = 1e-9
    damage_newton_iterations: int = 4
    differentiation: str = "straight-through"
    ste_temperature: float = 1e-3
    adjoint_polish_sweeps: int = 4
    filter_radius: float = 2.5
    projection_threshold: float = 0.5
    local_volume_radius: float = 6.0
    grip_elements: int = 2
    remat_load_steps: bool = False
    cg_maxiter: int = 5000

    def __post_init__(self):
        if self.differentiation not in DIFFERENTIATION_MODES:
            raise ValueError(f"differentiation must be one of {DIFFERENTIATION_MODES}, got {self.differentiation!r}")
        if not (self.phase_field_length > 0.0):
            raise ValueError("phase_field_length must be positive (cell widths)")
        if not (self.filter_radius > 0.0):
            raise ValueError("filter_radius must be positive (elements)")

    @property
    def shape(self) -> Tuple[int, int]:
        """Element grid shape ``(nely, nelx)`` of design and element fields."""
        return (int(self.nely if self.nely is not None else self.nelx), int(self.nelx))

    @property
    def element_size(self) -> float:
        return float(self.width) / int(self.nelx)


@dataclass(frozen=True)
class Loading:
    """Strain- or displacement-controlled load program.

    The load amplitude grows linearly, ``e_n = n * amplitude / steps`` for ``n = 1..steps``, with ``sweeps`` staggered
    sweeps (displacement solve, history update, damage solve) per step. For periodic cells ``amplitude`` is the final
    macroscopic strain along ``direction`` (Voigt ``(exx, eyy, gxy)``); for finite specimens it is the prescribed
    displacement of the loaded boundary in cell widths and ``direction`` is unused.
    Paper protocols: optimization ``20 x 2`` to 2 %, certification ``136 x 6`` to 2 %, supercells ``68 x 6``.
    """

    amplitude: float = 0.02
    steps: int = 136
    sweeps: int = 6
    direction: Tuple[float, float, float] = (1.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "direction", load_direction(self.direction))

    @classmethod
    def uniaxial(cls, angle_deg: float = 0.0, decimals: Optional[int] = None, **kwargs) -> "Loading":
        """Rotated uniaxial strain at ``angle_deg`` from the cell x axis (see :func:`load_direction`)."""
        return cls(direction=load_direction(float(angle_deg), decimals=decimals), **kwargs)


#: Optimization load program of the paper (20 steps x 2 sweeps to 2 % strain).
OPTIMIZATION_LOADING = Loading(amplitude=0.02, steps=20, sweeps=2)
#: Certification load program of the paper (136 steps x 6 sweeps to 2 % strain).
CERTIFICATION_LOADING = Loading(amplitude=0.02, steps=136, sweeps=6)


@dataclass(frozen=True)
class Disorder:
    """Correlated lognormal disorder of strength and fracture energy.

    Unit-mean lognormal multipliers with coefficients of variation ``strength_cov`` and ``toughness_cov``, same-point
    Pearson correlation ``cross_correlation`` and a Gaussian autocorrelation of length ``correlation_length`` (cell
    widths), sampled by a Karhunen-Loeve expansion truncated at ``energy_fraction`` of the field energy and at most
    ``max_modes`` modes. ``periodic=True`` uses the exact spectral expansion on the torus (all periodic cells and
    finite specimens of the paper); ``periodic=False`` the separable expansion on the open domain (the
    fracture-optimized twins of SI Section S7.2).
    """

    correlation_length: float = 0.15
    strength_cov: float = 0.25
    toughness_cov: float = 0.25
    cross_correlation: float = 0.75
    energy_fraction: float = 0.99
    max_modes: int = 256
    periodic: bool = True


@dataclass(frozen=True)
class Recipe:
    """Fracture topology optimization of one design (defaults: the CRAX-WU recipe, SI Table S1).

    Physics and discretization come from ``problem`` (resolution 100, ``l = 0.025``, straight-through gradients),
    ``loading`` (20 steps x 2 sweeps to 2 %) and ``disorder``.

    Objective: ``objective`` is ``"work"`` (absorbed work), ``"peak_load"`` (peak reaction) or ``"stiffness"``
    (pre-damage modulus, deterministic). Fracture objectives draw ``batch_size`` fresh realizations per iteration from
    the stream seeded by ``optimization_seed`` (``resample=True``) and minimize the CVaR of the normalized loss
    ``-W_s / W_ref`` over the batch, i.e. the mean of the worst ``ceil(cvar_fraction * batch)`` losses. ``W_ref`` is
    the objective of the first ``scale_samples`` of ``monitor_samples`` fixed monitor realizations
    (``monitor_seed``) at the initial design; the monitor set is evaluated every ``validation_every`` iterations.
    ``load_mode``: ``"fixed"`` (the loading direction), ``"random_angle"`` (one uniaxial direction drawn uniformly
    on [0, pi) per realization and iteration; CRAX-WOmega) or ``"preset_worst"`` (every realization under every
    direction of ``load_cases``; for the stiffness objective the worst case, SIMP-KOmega).

    Constraints and regularizers: volume fraction ``volume_fraction`` (MMA constraint plus exact shift projection of
    the physical density), grey penalty ``gray_weight * 4 mean(rho (1 - rho))``, optional local-volume minimum
    ``local_volume_min`` (p-norm smooth minimum of the disk average, penalty ``local_volume_weight`` and MMA
    constraint; CRAX-WU-LV), optional load-path connectivity penalty (finite specimens) and optional pre-damage
    stiffness floor ``stiffness_target`` relative to the fully solid design (MMA constraint).

    Optimizer: MMA with asymptotes (``asymptote_*``) and a projected dual solve (``dual_*``). ``move_limit`` (0.012
    for every paper design) is the per-iteration bound ``|x_new - x| <= move_limit`` on the design variables before
    the uniform volume-restoring shift. (The original scripts expressed it as ``min(move, step_size)`` with the
    nominal ``move = 0.03`` overridden by ``step_size = 0.012``; run summaries that record ``move = 0.03`` used 0.012.) Continuation: ``beta`` starts at ``beta_start`` and is multiplied by ``beta_factor`` (up to
    ``beta_max``) once the gate opens: at least ``gate_min_iterations`` at the current beta, design change below
    ``gate_change_tol`` (or ``gate_max_iterations`` reached), volume within ``gate_volume_tol``, constraints
    feasible, unless more than ``slope_cap`` of the elements would sit where the projection slope vanishes (with a
    local-volume bound, also unless the sharper projection would open a shortfall above ``local_volume_preview_tol``).
    If a stage stays infeasible for ``gate_max_iterations``, beta steps back down.

    Memory: ``sequential_batch=True`` differentiates the realizations of a batch one at a time (peak memory of a
    single realization; same result up to rounding, about ``batch_size`` times the wall time of a realization). ``beta_schedule="interval"``
    instead considers a raise every ``beta_interval`` iterations (used only by the 200-iteration extensions of two
    CRAX-WU-LV seed runs). The run stops early once the physical density changes by less than
    ``convergence_change_tol`` for ``convergence_patience`` iterations (after ``convergence_min_iterations``, grey
    fraction below ``convergence_gray_tol``, constraints feasible). After the run the design is projected at
    ``final_projection_beta`` if that is sharper than the final beta.
    """

    problem: Problem = field(default_factory=Problem)
    loading: Loading = field(default_factory=lambda: OPTIMIZATION_LOADING)
    disorder: Disorder = field(default_factory=Disorder)
    objective: str = "work"
    volume_fraction: float = 0.35
    load_mode: str = "fixed"
    load_cases: Optional[Tuple[Any, ...]] = None
    batch_size: int = 4
    cvar_fraction: float = 0.5
    resample: bool = True
    optimization_seed: int = 12345
    monitor_samples: int = 4
    monitor_seed: int = 7
    scale_samples: int = 1
    validation_every: int = 10
    max_iterations: int = 1000
    move_limit: float = 0.012
    gray_weight: float = 0.04
    local_volume_min: float = 0.0
    local_volume_weight: float = 20.0
    local_volume_pnorm: float = 16.0
    connectivity_weight: float = 0.0
    connectivity_target: float = 0.8
    connectivity_iterations: int = 24
    connectivity_power: float = 4.0
    stiffness_target: float = 0.0
    stiffness_reference: Optional[float] = None
    stiffness_tolerance: float = 1e-4
    objective_smoothing: str = "straight-through"
    peak_temperature: float = 0.05
    onset_threshold: float = 0.02
    onset_temperature: float = 0.005
    beta_schedule: str = "gated"
    beta_interval: int = 15
    beta_start: float = 1.0
    beta_factor: float = 1.5
    beta_max: float = 1024.0
    gate_min_iterations: int = 8
    gate_max_iterations: int = 20
    gate_change_tol: float = 5e-3
    gate_volume_tol: float = 5e-3
    gate_gray_target: float = 0.0
    gate_require_stiffness: bool = True
    slope_cap: float = 0.5
    local_volume_preview_tol: float = 1e-3
    final_projection_beta: float = 64.0
    convergence_stop: bool = True
    convergence_change_tol: float = 1.5e-2
    convergence_patience: int = 8
    convergence_min_iterations: int = 150
    convergence_gray_tol: float = 0.03
    convergence_require_beta_max: bool = False
    asymptote_width: float = 0.35
    asymptote_increase: float = 1.2
    asymptote_decrease: float = 0.7
    dual_iterations: int = 80
    dual_step: float = 5.0
    dual_max: float = 1.0e6
    initial_dip_amplitude: float = 0.5
    initial_design: Optional[str] = None
    sequential_batch: bool = False

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if self.load_mode not in LOAD_MODES:
            raise ValueError(f"load_mode must be one of {LOAD_MODES}, got {self.load_mode!r}")
        if self.beta_schedule not in BETA_SCHEDULES:
            raise ValueError(f"beta_schedule must be one of {BETA_SCHEDULES}, got {self.beta_schedule!r}")
        if self.load_mode == "preset_worst" and not self.load_cases:
            raise ValueError("load_mode='preset_worst' needs load_cases")
        if self.load_cases is not None:
            object.__setattr__(self, "load_cases", tuple(
                c if isinstance(c, str) else tuple(float(v) for v in c) for c in self.load_cases))


@dataclass(frozen=True)
class CertificationProtocol:
    """The paper's fixed evaluation protocol (SI Section S5).

    The design variables are filtered (``problem.filter_radius``) and projected at ``beta`` on their native grid, the
    physical density is block-replicated ``refinement`` times (100 -> 200, ``l/h = 5``) and solved without filter
    with ``loading`` (136 steps x 6 sweeps to 2 %) on held-out realizations: seeds ``seeds`` x ``samples`` samples,
    each defined once on a ``reference_grid``-column reference grid and spectrally truncated to the evaluation mesh,
    so all square designs and resolutions see the same continuum fields. ``problem`` supplies material, floors and
    phase-field length (its ``nelx``/``nely`` are replaced by the evaluation grid). The 12-angle roses use
    :data:`ROSE_PROTOCOL` (seeds 424242-424245 x 4 samples) at :data:`ROSE_ANGLES`.
    """

    problem: Problem = field(default_factory=Problem)
    loading: Loading = field(default_factory=lambda: CERTIFICATION_LOADING)
    disorder: Disorder = field(default_factory=Disorder)
    refinement: int = 2
    beta: float = 1024.0
    seeds: Tuple[int, ...] = (424242, 424243, 424244)
    samples: int = 16
    reference_grid: int = 400

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))


CERTIFICATION_PROTOCOL = CertificationProtocol()
ROSE_PROTOCOL = CertificationProtocol(seeds=(424242, 424243, 424244, 424245), samples=4)
ROSE_ANGLES = tuple(range(0, 180, 15))


# ---------------------------------------------------------------------------------------------------------------
# JSON round trip
# ---------------------------------------------------------------------------------------------------------------
def to_dict(obj) -> dict:
    """Nested plain-dict form of a config dataclass (tuples become lists)."""
    if dataclasses.is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


_NESTED = {
    "material": Material, "problem": Problem, "loading": Loading, "disorder": Disorder,
}

# earlier field names still accepted when reading a file ({class name: {earlier name: field}})
_RENAMED_FIELDS = {"Recipe": {"training_seed": "optimization_seed"}}


def from_dict(cls, data: dict):
    """Build config dataclass ``cls`` from a (possibly partial) dict; missing fields take their defaults.

    Unknown keys raise ``TypeError`` so that typos in recipe files do not pass silently.
    """
    if data is None:
        return cls()
    renamed = _RENAMED_FIELDS.get(cls.__name__, {})
    if renamed:
        data = dict(data)
        for old, new in renamed.items():
            if old in data:
                if new in data:
                    raise TypeError(f"{cls.__name__}: both {old!r} (earlier name) and {new!r} given")
                data[new] = data.pop(old)
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise TypeError(f"unknown {cls.__name__} fields: {unknown}")
    kwargs = {}
    for key, value in data.items():
        if key in _NESTED and isinstance(value, dict):
            value = from_dict(_NESTED[key], value)
        elif isinstance(value, list):
            value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
        kwargs[key] = value
    return cls(**kwargs)


def save_json(obj, path: Union[str, Path]) -> None:
    Path(path).write_text(json.dumps(to_dict(obj), indent=2) + "\n", encoding="utf-8")


def load_json(cls, path: Union[str, Path]):
    return from_dict(cls, json.loads(Path(path).read_text(encoding="utf-8")))


def load_recipe(path: Union[str, Path]) -> Recipe:
    """Read a recipe file: either the :func:`to_dict` form of a :class:`Recipe` or a descriptive config file of
    ``configs/optimization/`` that carries it under the key ``"crax"``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return from_dict(Recipe, data.get("crax", data))


def load_protocol(path: Union[str, Path]) -> CertificationProtocol:
    """Read an evaluation protocol file (the :func:`to_dict` form, or a ``configs/evaluation/`` file carrying it
    under ``"crax"``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return from_dict(CertificationProtocol, data.get("crax", data))


# names of the finite benchmarks in the original run summaries -> specimen names of this package
ORIGINAL_SPECIMEN_NAMES = {
    "periodic_cell": "periodic_cell", "precracked_tension": "sent", "grip_tension": "tension",
    "notched_tpb_canon": "notched_bending", "notched_tpb_canon_v": "vnotched_bending",
    "unnotched_tpb_canon": "unnotched_bending", "cantilever": "cantilever_top", "cantilever_mid": "cantilever_mid",
    "cantilever_bot": "cantilever_bottom", "cantilever_precracked": "cantilever_precracked",
    "precracked_shear_canon": "sent_shear", "precracked_mixed_canon": "sent_mixed", "l_shaped_winkler": "l_bracket",
    "sent_miehe": "wu_sent_tension", "shear_miehe": "wu_sent_shear",
}


def recipe_from_run_summary(summary: dict, material: Optional[Material] = None, move_limit: float = 0.012,
                            load_mode: str = "fixed", load_cases=None, optimization_seed: int = 12345,
                            slope_cap: float = 0.5, local_volume_preview_tol: float = 1e-3,
                            initial_dip_amplitude: float = 0.5, initial_design: Optional[str] = None) -> Recipe:
    """Recipe of an original optimization run from its ``summary.json``.

    The summaries do not record some settings, which are therefore arguments: the material (the summaries omit the
    environment overrides of ``E, Gc, ft, nu``; CRAX-MWOmega used ``Gc = 5.0176e-5``), the effective MMA move limit
    (0.012 for every paper run; the summary's ``move = 0.03`` was overridden by ``step_size = 0.012``), the load
    mode and load cases of the optimization, the optimization seed (``rng_seed`` of the original scripts, 12345
    unless the run varied it), the slope cap and the
    local-volume preview tolerance of the continuation, the initial dip and any warm-start design. The phase-field
    length and the filter radius are read from the summary and never derived from the mesh.
    """
    s = dict(summary)
    final = s.get("final") or {}
    if "phase_field_length" not in s:
        raise ValueError("the summary does not record phase_field_length; pass it explicitly instead of deriving it")
    penalties = {float(s.get(k, 3.0)) for k in ("penal_e", "penal_gc", "penal_strength")}
    if len(penalties) != 1:
        raise ValueError(f"different SIMP exponents {penalties} are not supported")
    dsm, grad = s.get("damage_solve_mode", "projected"), s.get("damage_gradient_mode", "straight-through")
    if (dsm, grad) == ("projected", "straight-through"):
        differentiation = "straight-through"
    elif (dsm, grad) == ("projected_adjoint", "hard"):
        differentiation = "exact-adjoint"
    else:
        raise ValueError(f"damage solve {dsm!r} with gradient mode {grad!r} is not a paper configuration")
    base = material or Material()
    mat = dataclasses.replace(base, E_min_ratio=float(s.get("e_min_ratio", base.E_min_ratio)),
                              ft_min_ratio=float(s.get("strength_min_ratio", base.ft_min_ratio)),
                              simp_exponent=penalties.pop())
    kres = s.get("damage_kres")
    problem = Problem(
        nelx=int(s["nelx"]), nely=int(s["nely"]), specimen=ORIGINAL_SPECIMEN_NAMES[s.get("benchmark", "periodic_cell")],
        material=mat, phase_field_length=float(s["phase_field_length"]),
        residual_stiffness=float(kres if kres is not None else s.get("e_min_ratio", 1e-9)),
        damage_newton_iterations=int(s.get("pfczm_damage_newton_iters", 4)), differentiation=differentiation,
        ste_temperature=float(s.get("damage_ste_tau", 1e-3)), filter_radius=float(s["rmin"]),
        local_volume_radius=float(s.get("local_volume_radius", 6.0)), grip_elements=int(s.get("grip_elements", 2)),
        remat_load_steps=bool(s.get("remat_load_steps", False)))
    loading = Loading(amplitude=float(s["max_uy"]), steps=int(s["steps"]), sweeps=int(s["stagger_iters"]),
                      direction=s.get("macro_strain") or "uniaxial_x")
    disorder = Disorder(correlation_length=float(s.get("kl_correlation_length", 0.15)),
                        strength_cov=float(s.get("kl_strength_cov", 0.25)),
                        toughness_cov=float(s.get("kl_toughness_cov", 0.25)),
                        cross_correlation=float(s.get("kl_cross_correlation", 0.75)),
                        energy_fraction=float(s.get("kl_energy", 0.99)), max_modes=int(s.get("kl_max_modes", 256)),
                        periodic=s.get("sample_model", "kl_lognormal_periodic") == "kl_lognormal_periodic")
    objective = {"work": "work", "paper_work": "work", "peak_load": "peak_load", "stiffness": "stiffness"}[
        s.get("objective_mode", "work")]
    conv_gray = float(s.get("convergence_gray_tol", -1.0))
    return Recipe(
        problem=problem, loading=loading, disorder=disorder, objective=objective,
        volume_fraction=float(s["volfrac"]), load_mode=load_mode, load_cases=load_cases,
        batch_size=int(s.get("random_batch_size") or s.get("samples", 4)),
        # "resample_training" is the key name of the recorded run summaries (fresh realizations every iteration)
        cvar_fraction=float(s.get("cvar_tail_fraction", 0.5)), resample=bool(s.get("resample_training", True)),
        optimization_seed=int(optimization_seed), monitor_samples=int(s.get("samples", 4)),
        monitor_seed=int(s.get("seed", 7)),
        validation_every=int(s.get("validation_every", 10)), max_iterations=int(s.get("maxit", 1000)),
        move_limit=float(move_limit), gray_weight=float(s.get("gray_weight", 0.04)),
        local_volume_min=float(s.get("local_volume_min", 0.0)), local_volume_weight=float(s.get("local_volume_weight", 20.0)),
        local_volume_pnorm=float(s.get("local_volume_pnorm", 16.0)),
        connectivity_weight=float(s.get("connectivity_weight", 0.0)),
        connectivity_target=float(s.get("connectivity_target", 0.8)),
        stiffness_target=float(s.get("stiffness_target", 0.0)), stiffness_reference=s.get("stiffness_ref"),
        stiffness_tolerance=float(s.get("stiffness_feasibility_tol", 1e-4)),
        objective_smoothing=str(final.get("objective_smoothing", "straight-through")),
        peak_temperature=float(final.get("objective_peak_temperature", 0.05)),
        onset_threshold=float(final.get("damage_onset_threshold", 0.02)),
        onset_temperature=float(final.get("damage_onset_temperature", 0.005)),
        beta_schedule=str(s.get("beta_schedule", "gated")), beta_interval=int(s.get("beta_interval", 15)),
        beta_start=float(s.get("beta_start", 1.0)), beta_factor=float(s.get("beta_factor", 1.5)),
        beta_max=float(s.get("beta_max", 1024.0)), gate_min_iterations=int(s.get("beta_gated_min_iterations", 8)),
        gate_max_iterations=int(s.get("beta_gated_max_iterations", 20)),
        gate_change_tol=float(s.get("beta_gated_change_tol", 5e-3)),
        gate_volume_tol=float(s.get("beta_gated_volume_tol", 5e-3)),
        gate_gray_target=float(s.get("beta_gated_gray_target", 0.0)),
        gate_require_stiffness=bool(s.get("beta_gated_require_stiffness", True)), slope_cap=float(slope_cap),
        local_volume_preview_tol=float(local_volume_preview_tol),
        final_projection_beta=float(s.get("final_projection_beta", 64.0)),
        convergence_stop=bool(s.get("convergence_stop_enabled", True)),
        convergence_change_tol=float(s.get("convergence_density_change_tol", 1.5e-2)),
        convergence_patience=int(s.get("convergence_patience", 8)),
        convergence_min_iterations=int(s.get("convergence_min_iterations", 150)),
        convergence_gray_tol=conv_gray,
        convergence_require_beta_max=bool(s.get("convergence_require_beta_max", False)),
        initial_dip_amplitude=float(initial_dip_amplitude), initial_design=initial_design,
    )
