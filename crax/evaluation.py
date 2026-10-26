"""Forward simulation and the certification protocol.

* :func:`simulate` -- load history of design variables on their own grid (filter and projection at ``beta``), as in
  optimization, supercells and finite specimens.
* :func:`simulate_density` -- load history of a physical density (no filter), the forward solve of certification.
* :func:`certify` -- the paper's certification protocol (SI Section S5): physical density at ``beta = 1024`` on the
  native grid, ``2 x 2`` block replication, ``136 x 6`` load steps to 2 % strain, held-out realizations defined on a
  ``400``-column reference grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import disorder as disorder_mod
from .config import CertificationProtocol, Loading, Problem, load_direction
from .designs import Design, DesignLike, as_design
from .filters import upsample_block
from .homogenization import PeriodicCellSolver
from .mesh import DTYPE
from .solver import trapz_from_zero
from .specimens import make_solver


@dataclass
class SimulationResult:
    """Load history of one simulation.

    ``strain`` are the load amplitudes ``e_n`` (``n = 1..N``; macroscopic strain of a cell, displacement of a finite
    specimen), ``reaction`` the conjugate reactions ``R_n`` (for a cell ``|Omega| sigma_bar : eps_hat``, the
    homogenized stress along the load direction times the cell area), ``work`` the absorbed work (trapezoid of
    ``|R|`` from zero), ``peak_stress`` ``max |R|``, ``strain_at_peak``, ``damage_onset_strain`` (first step with
    maximum nodal damage above 0.5, -1 if none), ``max_damage`` per step and ``damage`` the final nodal damage on
    the ``(nely + 1, nelx + 1)`` grid. ``response`` keeps the raw solver output (full histories) when requested.
    """

    strain: np.ndarray
    reaction: np.ndarray
    work: float
    peak_stress: float
    strain_at_peak: float
    damage_onset_strain: float
    max_damage: np.ndarray
    damage: Optional[np.ndarray] = None
    response: Optional[dict] = None

    def to_dict(self, history: bool = True) -> dict:
        out = {"work": self.work, "peak_stress": self.peak_stress, "strain_at_peak": self.strain_at_peak,
               "damage_onset_strain": self.damage_onset_strain, "final_max_damage": float(self.max_damage[-1])}
        if history:
            out.update(strain=self.strain.tolist(), reaction=self.reaction.tolist())
        return out


def _onset(strain, max_damage) -> float:
    above = np.asarray(max_damage) > 0.5
    return float(np.asarray(strain)[int(np.argmax(above))]) if np.any(above) else -1.0


def _std_damage_grid(solver, d) -> np.ndarray:
    d = np.asarray(jax.device_get(d))
    if solver.periodic and d.size == solver.nelx * solver.nely:
        d = d[np.asarray(solver.std_node_map)]
    return d.reshape(solver.nelx + 1, solver.nely + 1).T


def _realization_vectors(realization, ne: int, shape):
    """Element-order (strength, toughness) multipliers from None, a (strength, toughness) pair of vectors or grids,
    or a sample dict of :mod:`crax.disorder` holding one realization."""
    if realization is None:
        one = jnp.ones(ne, dtype=DTYPE)
        return one, one
    if isinstance(realization, dict):
        if realization["strength_multiplier"].ndim != 1:
            raise ValueError("pass one realization (use crax.disorder.take(samples, i))")
        return (jnp.asarray(realization["strength_multiplier"], dtype=DTYPE),
                jnp.asarray(realization["toughness_multiplier"], dtype=DTYPE))
    strength, toughness = realization
    out = []
    for field_ in (strength, toughness):
        arr = np.asarray(field_) if not isinstance(field_, jax.Array) else field_
        if arr.ndim == 2:
            if tuple(arr.shape) != tuple(shape):
                raise ValueError(f"realization grid {arr.shape} does not match the element grid {shape}")
            out.append(disorder_mod.grid_to_elements(np.asarray(arr)))
        else:
            out.append(jnp.asarray(arr, dtype=DTYPE))
    return out[0], out[1]


def physical_density(design: DesignLike, problem: Optional[Problem] = None, beta: Optional[float] = None) -> np.ndarray:
    """Physical density ``P_beta(F x)`` of a design on its native grid (periodic filter for periodic cells)."""
    design = as_design(design, beta)
    problem = Problem() if problem is None else problem
    nely, nelx = design.shape
    prob = replace(problem, nelx=int(nelx), nely=int(nely))
    solver = make_solver(prob, Loading(steps=1, sweeps=1)) if prob.specimen == "periodic_cell" else None
    if solver is None:
        from .solver import FractureSolver
        solver = FractureSolver(prob, Loading(steps=1, sweeps=1))
    rho = solver.physical_density(jnp.asarray(design.x, dtype=DTYPE), beta=jnp.asarray(design.beta, dtype=DTYPE),
                                  eta=solver.eta_intermediate)
    return np.asarray(jax.device_get(rho))


def simulate(design: DesignLike, problem: Optional[Problem] = None, loading: Optional[Loading] = None,
             realization=None, beta: Optional[float] = None, history: bool = False, solver=None) -> SimulationResult:
    """Forward fracture simulation of design variables on their own grid.

    The design is filtered and projected at ``beta`` (default: the design's) inside the solve, exactly as during
    optimization. ``problem`` defaults to the paper's periodic cell (its grid is set from the design),
    ``loading`` to the certification program along x; ``realization`` is None (deterministic), a
    ``(strength, toughness)`` pair of element-order vectors or ``(nely, nelx)`` grids, or a one-realization sample
    dict. ``history=True`` keeps all field histories in ``result.response``. Pass ``solver`` to reuse a compiled
    solver across calls.
    """
    design = as_design(design, beta)
    problem = Problem() if problem is None else problem
    loading = Loading() if loading is None else loading
    nely, nelx = design.shape
    if solver is None:
        solver = make_solver(replace(problem, nelx=int(nelx), nely=int(nely)), loading)
    s, t = _realization_vectors(realization, solver.ne, (solver.nely, solver.nelx))
    response = solver.forward_sample(jnp.asarray(design.x, dtype=DTYPE), s, t,
                                     beta=jnp.asarray(design.beta, dtype=DTYPE),
                                     eta=jnp.asarray(solver.eta_intermediate, dtype=DTYPE))
    strain = np.asarray(jax.device_get(response["displacements"]))
    reaction = np.asarray(jax.device_get(response["reactions"]))
    max_damage = np.asarray(jax.device_get(response["max_damage"]))
    abs_r = np.abs(reaction)
    final = np.asarray(jax.device_get(response["final_damage"]))
    return SimulationResult(
        strain=strain, reaction=reaction, work=float(jax.device_get(response["absorbed_work"])),
        peak_stress=float(jax.device_get(response["peak_reaction"])),
        strain_at_peak=float(strain[int(np.argmax(abs_r))]), damage_onset_strain=_onset(strain, max_damage),
        max_damage=max_damage, damage=final.reshape(solver.nelx + 1, solver.nely + 1).T,
        response=jax.device_get(response) if history else None)


def simulate_density(density, problem: Optional[Problem] = None, loading: Optional[Loading] = None,
                     realization=None, solver=None) -> SimulationResult:
    """Forward simulation of a physical density grid ``(nely, nelx)`` without filter or projection.

    This is the forward solve of the certification protocol (pass a NumPy array to reproduce it exactly: the SIMP
    fields are then formed in NumPy, as in the paper's runs).
    """
    problem = Problem() if problem is None else problem
    loading = Loading() if loading is None else loading
    rho = density if isinstance(density, jax.Array) else np.asarray(density, dtype=np.float64)
    nely, nelx = rho.shape
    if solver is None:
        solver = make_solver(replace(problem, nelx=int(nelx), nely=int(nely)), loading)
    s, t = _realization_vectors(realization, solver.ne, (solver.nely, solver.nelx))
    strain, reaction, max_damage, d = solver.forward_from_density(rho, s, t)
    work = float(jax.device_get(trapz_from_zero(jnp.abs(reaction), strain)))
    peak = float(jax.device_get(jnp.max(jnp.abs(reaction))))
    strain = np.asarray(jax.device_get(strain))
    reaction = np.asarray(jax.device_get(reaction))
    max_damage = np.asarray(jax.device_get(max_damage))
    return SimulationResult(strain=strain, reaction=reaction, work=work, peak_stress=peak,
                            strain_at_peak=float(strain[int(np.argmax(np.abs(reaction)))]),
                            damage_onset_strain=_onset(strain, max_damage), max_damage=max_damage,
                            damage=_std_damage_grid(solver, d))


def stiffness(design: DesignLike, problem: Optional[Problem] = None, direction="uniaxial_x",
              beta: Optional[float] = None) -> float:
    """Pre-damage homogenized modulus ``|R(e_1)| / e_1`` of the undamaged cell along ``direction``.

    For a rotated uniaxial strain this is the uniaxial-strain modulus ``v' C v`` of the homogenized stiffness; the
    stiffness-optimal SIMP baselines maximize it (relative to the fully solid cell).
    """
    design = as_design(design, beta)
    problem = Problem() if problem is None else problem
    nely, nelx = design.shape
    loading = Loading(amplitude=0.02, steps=20, sweeps=1, direction=load_direction(direction))
    solver = make_solver(replace(problem, nelx=int(nelx), nely=int(nely)), loading)
    return float(jax.device_get(solver.pre_damage_stiffness(
        jnp.asarray(design.x, dtype=DTYPE), beta=jnp.asarray(design.beta, dtype=DTYPE),
        eta=jnp.asarray(solver.eta_intermediate, dtype=DTYPE))))


def homogenized_stiffness(design: DesignLike, problem: Optional[Problem] = None,
                          beta: Optional[float] = None) -> np.ndarray:
    """Homogenized stiffness ``C`` (3 x 3, Voigt ``(xx, yy, xy)`` with engineering shear) of the undamaged cell.

    Column ``i`` is the homogenized stress (Hill-Mandel energy derivative) under the unit macroscopic strain ``i``,
    per unit cell area. ``v' C v`` with ``v = (c^2, s^2, 2 s c)`` is the uniaxial-strain modulus, equal to
    :func:`stiffness` divided by the cell area; see :func:`directional_modulus`.
    """
    design = as_design(design, beta)
    problem = Problem() if problem is None else problem
    nely, nelx = design.shape
    solver = PeriodicCellSolver(replace(problem, nelx=int(nelx), nely=int(nely), specimen="periodic_cell"),
                                Loading(amplitude=1e-3, steps=1, sweeps=1))
    _, Ee, Gce, ft = solver.material_fields(jnp.asarray(design.x, dtype=DTYPE), beta=jnp.asarray(design.beta, dtype=DTYPE),
                                            eta=solver.eta_intermediate)
    d0 = solver.d0
    amplitude = 1e-3
    area = solver.width * solver.height
    C = np.zeros((3, 3))
    for i in range(3):
        e = jnp.zeros(3, dtype=DTYPE).at[i].set(1.0)
        U = solver.u_solve_cell(d0, Ee, Gce, ft, jnp.asarray(amplitude, dtype=DTYPE), macro_voigt=e)
        grad = jax.grad(lambda v: solver.cell_strain_energy(U, d0, Ee, Gce, ft, v))(amplitude * e)
        C[:, i] = np.asarray(jax.device_get(grad)) / area / amplitude
    return 0.5 * (C + C.T)


def directional_modulus(C, angle_deg, kind: str = "stress") -> float:
    """Directional modulus of a homogenized stiffness ``C`` at ``angle_deg`` from the cell x axis.

    ``kind="stress"``: Young's modulus under uniaxial stress, ``1 / (u' C^-1 u)`` with ``u = (c^2, s^2, s c)`` (the
    quantity measured on the printed dogbones); ``kind="strain"``: uniaxial-strain modulus ``v' C v`` with
    ``v = (c^2, s^2, 2 s c)`` (the loading of the simulations).
    """
    t = np.radians(float(angle_deg))
    c, s = np.cos(t), np.sin(t)
    if kind == "stress":
        u = np.array([c * c, s * s, s * c])
        return float(1.0 / (u @ np.linalg.solve(np.asarray(C), u)))
    if kind == "strain":
        v = np.array([c * c, s * s, 2.0 * s * c])
        return float(v @ np.asarray(C) @ v)
    raise ValueError("kind must be 'stress' or 'strain'")


# ---------------------------------------------------------------------------------------------------------------
# Certification protocol
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class CertificationResult:
    """Per-realization rows of a certification run.

    Each row: ``design``, ``angle`` (degrees, or None for an explicit direction), ``seed``, ``sample``, ``work``,
    ``peak_stress``, ``strain_at_peak``, ``final_max_damage``, ``damage_onset_strain``, ``cell_area`` (the reaction
    is per cell, so divide by it for per-area values), ``solid_fraction`` (mean of the design variables),
    ``physical_fraction`` (mean physical density at the native grid) and ``specific_divisor`` (the design's
    ``specific_value_divisor``, else its solid fraction), by which specific values are divided.
    """

    rows: list = field(default_factory=list)
    protocol: Optional[CertificationProtocol] = None

    def values(self, design: str, quantity: str = "work", angle=None, specific: bool = False,
               per_area: bool = False) -> np.ndarray:
        """Values of one design (ordered by seed, sample), optionally specific and/or per unit cell area."""
        rows = sorted((r for r in self.rows if r["design"] == design and (angle is None or r["angle"] == angle)),
                      key=lambda r: (r["seed"], r["sample"]))
        out = np.array([r[quantity] for r in rows], dtype=float)
        if per_area:
            out = out / np.array([r["cell_area"] for r in rows])
        if specific:
            out = out / np.array([r["specific_divisor"] for r in rows])
        return out


def _certification_direction(angle, direction):
    if direction is not None:
        return None, load_direction(direction)
    if angle is None or float(angle) == 0.0:
        return (0 if angle is None else angle), (1.0, 0.0, 0.0)
    # the paper's rose rows used directions rounded to 6 decimals
    return angle, load_direction(float(angle), decimals=6)


def certify(designs, protocol: Optional[CertificationProtocol] = None, angles: Sequence = (0,),
            direction=None, samples: Optional[Iterable[int]] = None, progress=None) -> CertificationResult:
    """Evaluate designs under the certification protocol on the held-out realizations.

    ``designs`` is one design or a list (``Design``, folders, ``.npy`` paths or arrays; a dict maps names to
    designs). ``angles`` are load directions in degrees (rotated uniaxial strain; 0 is the exact x direction, other
    angles are rounded to 6 decimals as in the paper's roses), or pass an explicit Voigt ``direction``. ``samples``
    restricts the sample indices (the realizations are still drawn with ``protocol.samples`` per seed, so a subset
    reproduces the full run's rows). Square cells share realizations (paired); a rectangular cell (the regular
    hexagon) gets its own reference grid of ``round(reference_grid * nely / nelx)`` rows.
    """
    protocol = CertificationProtocol() if protocol is None else protocol
    if isinstance(designs, dict):
        items = [(str(k), as_design(v)) for k, v in designs.items()]
    else:
        if not isinstance(designs, (list, tuple)):
            designs = [designs]
        items = []
        for i, src in enumerate(designs):
            d = as_design(src)
            name = d.name if isinstance(src, (Design, str)) or hasattr(src, "parts") else f"design_{i}"
            items.append((name, d))
    factor = int(protocol.refinement)
    sample_ids = list(range(int(protocol.samples))) if samples is None else [int(s) for s in samples]
    result = CertificationResult(protocol=protocol)
    if direction is not None:
        angles = (None,)
    for angle in angles:
        label_angle, voigt = _certification_direction(angle, direction)
        loading = replace(protocol.loading, direction=voigt)
        solvers: dict = {}
        densities = {}
        for name, design in items:
            native = replace(protocol.problem, specimen="periodic_cell")
            rho_native = physical_density(design, native, beta=protocol.beta if protocol.beta else design.beta)
            densities[name] = (upsample_block(rho_native, factor) if factor > 1 else rho_native, float(np.mean(rho_native)))
        for seed in protocol.seeds:
            fields_cache: dict = {}
            for name, design in items:
                nely, nelx = design.shape
                ny, nx = nely * factor, nelx * factor
                key = (nx, ny, nelx, nely)
                if key not in solvers:
                    prob = replace(protocol.problem, specimen="periodic_cell", nelx=nx, nely=ny)
                    solvers[key] = PeriodicCellSolver(prob, loading)
                if key not in fields_cache:
                    ref_nx = int(protocol.reference_grid)
                    ref_ny = int(round(ref_nx * nely / nelx))
                    coeffs = disorder_mod.reference_spectrum(seed, int(protocol.samples), ref_nx, ref_ny,
                                                             protocol.disorder)
                    fields_cache[key] = disorder_mod.fields_at_resolution(coeffs, nx, ny, protocol.disorder)
                s_grid, g_grid = fields_cache[key]
                rho, phys = densities[name]
                for si in sample_ids:
                    res = simulate_density(rho, realization=(disorder_mod.grid_to_elements(s_grid[si]),
                                                             disorder_mod.grid_to_elements(g_grid[si])),
                                           solver=solvers[key])
                    solver = solvers[key]
                    row = {"design": name, "angle": label_angle, "direction": list(voigt), "seed": int(seed),
                           "sample": int(si), "work": res.work, "peak_stress": res.peak_stress,
                           "strain_at_peak": res.strain_at_peak, "final_max_damage": float(res.max_damage[-1]),
                           "damage_onset_strain": res.damage_onset_strain,
                           "cell_area": float(solver.width * solver.height),
                           "solid_fraction": design.solid_fraction, "physical_fraction": phys,
                           "specific_divisor": design.specific_divisor,
                           "nx": int(nx), "ny": int(ny)}
                    result.rows.append(row)
                    if progress is not None:
                        progress(row)
    return result
