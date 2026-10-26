"""JSON command line of CRAX: ``crax simulate | evaluate | optimize | certify``.

Each command reads one JSON object (a file path, or ``-`` for standard input), validates it against the schemas in
``agents/schemas/``, runs, and prints one JSON object on standard output; progress goes to standard error. Exit codes:
0 success, 1 invalid input (``"status": "error"`` with the offending field), 2 runtime failure.

* ``simulate`` -- one design along one direction on one or more realizations, with stress-strain histories.
* ``evaluate`` -- one design over a set of directions (default: the 12-direction rose); direction means, swing, worst
  direction and the direction dependence ``D``.
* ``optimize`` -- fracture topology optimization (defaults: the paper's CRAX-WU recipe); writes a binarized design
  folder that the other commands read.
* ``certify`` -- a design against reference designs under the certification protocol, with paired statistics.

Every output repeats the fully resolved input, the units and the phase-field length used. ``agents/AGENTS.md``
describes the commands for agents; ``docs/physics.md`` the model. Evaluations follow the certification protocol of
:func:`crax.certify` exactly (physical density at ``beta`` on the native grid, block replication, held-out
realizations defined on the reference grid), with the load program and refinement of the chosen protocol.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "agents" / "schemas"
COMMANDS = ("simulate", "evaluate", "optimize", "certify")

# named realization sets (seeds x samples per seed), the paper's held-out sets
REALIZATION_SETS = {
    "certification_uniaxial": ((424242, 424243, 424244), 16),
    "certification_rose": ((424242, 424243, 424244, 424245), 4),
}
OPTIMIZATION_SEEDS = (12345, 7)

# named evaluation protocols: block replication of the native grid, projection beta (None: the design's own),
# strain window, load steps, staggered sweeps
PROTOCOLS = {
    "certification": {"refinement": 2, "beta": 1024.0, "max_strain": 0.02, "load_steps": 136, "staggered_sweeps": 6},
    "optimization": {"refinement": 1, "beta": None, "max_strain": 0.02, "load_steps": 20, "staggered_sweeps": 2},
}

# reference presets: the canonical and SIMP references of the paper's certification tables, in the paper's table
# order (SI Tables S5, S6 and S15; the order fixes the shared random stream of the comparisons)
PRESETS = {
    "paper_uniaxial": ("running_bond", "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega",
                       "regular_hexagon"),
    "paper_rose": ("running_bond", "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega",
                   "regular_hexagon"),
}

# resampling of the statistics (the paper's values): comparisons and coefficients of variation share one stream
# (``random_seed``), the direction dependence D has its own (``direction_dependence_seed``)
STATISTICS_DEFAULTS = {"bootstrap_resamples": 10000, "random_seed": 20261009, "cv_resamples": 2000,
                       "direction_dependence_resamples": 20000, "direction_dependence_seed": 20261012}

UNITS = {
    "length": "cell width L",
    "stress": "code stress unit S (the production material has E = 210 S, ft = 0.32 S)",
    "fracture_energy": "S * L",
    "work": "S (energy per unit cell volume; per unit area and thickness in plane strain)",
    "strain": "dimensionless",
    "angle": "degrees from the cell x axis",
}

HARDWARE_NOTE = ("per-realization results after the peak differ by about 1 % between GPU models and JAX builds "
                 "(ensemble means are unbiased); compare designs on the same hardware, paired on realizations")


class InputError(Exception):
    """Invalid input; ``path`` is the JSON path of the offending field."""

    def __init__(self, message: str, path: str = "", kind: str = "validation"):
        super().__init__(message)
        self.path = path
        self.kind = kind


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------------------------
def load_schema_store() -> Optional[dict]:
    """All schemas of ``agents/schemas`` keyed by ``$id``, or None when the folder is not available."""
    if not SCHEMA_DIR.is_dir():
        return None
    store = {}
    for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        store[schema["$id"]] = schema
    return store


def validate(command: str, data: dict, kind: str = "input") -> list:
    """Validate ``data`` against ``<command>.<kind>.schema.json``; returns warnings (raises :class:`InputError`)."""
    store = load_schema_store()
    if store is None:
        return [f"schemas not found at {SCHEMA_DIR}; input checked by the configuration classes only"]
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - jsonschema is a dependency
        return ["jsonschema is not installed; input checked by the configuration classes only"]
    schema = next(s for s in store.values() if s["$id"].endswith(f"/{command}.{kind}.schema.json"))
    validator_cls = jsonschema.validators.validator_for(schema)
    try:
        from referencing import Registry, Resource
        registry = Registry().with_resources([(sid, Resource.from_contents(s)) for sid, s in store.items()])
        validator = validator_cls(schema, registry=registry)
    except ImportError:  # older jsonschema
        resolver = jsonschema.RefResolver(base_uri=schema["$id"], referrer=schema, store=store)
        validator = validator_cls(schema, resolver=resolver)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        err = errors[0]
        path = "$" + "".join(f"[{p!r}]" if isinstance(p, str) else f"[{p}]" for p in err.absolute_path)
        raise InputError(err.message, path)
    return []


# ---------------------------------------------------------------------------------------------------------------
# input -> configuration
# ---------------------------------------------------------------------------------------------------------------
def build_problem(model: Optional[dict]):
    """``crax.Problem`` from the ``model`` block (phase-field length required; no grid fields)."""
    import crax
    if model is None:
        raise InputError("model block missing", "$['model']")
    if "phase_field_length" not in model:
        raise InputError("model.phase_field_length is required (cell widths; the paper uses 0.025)",
                         "$['model']['phase_field_length']")
    try:
        return crax.from_dict(crax.Problem, dict(model))
    except (TypeError, ValueError) as exc:
        raise InputError(str(exc), "$['model']") from exc


def build_disorder(block: Optional[dict]):
    import crax
    try:
        return crax.from_dict(crax.Disorder, dict(block or {}))
    except (TypeError, ValueError) as exc:
        raise InputError(str(exc), "$['disorder']") from exc


def resolve_protocol(block: dict) -> dict:
    """Named protocol values with any overrides; overriding a named protocol makes it ``custom``."""
    name = block.get("name", "custom")
    base = dict(PROTOCOLS.get(name, PROTOCOLS["certification"]))
    overrides = {k: v for k, v in block.items() if k != "name"}
    resolved = dict(base)
    resolved.update(overrides)
    if name in PROTOCOLS and any(base.get(k) != v for k, v in overrides.items()):
        name = "custom"
    resolved["name"] = name
    return resolved


def resolve_realizations(block: dict) -> dict:
    """Resolved realization spec: ``kind`` (named / deterministic / fresh), seeds, samples per seed, sample ids."""
    kind = block["set"]
    if kind == "deterministic":
        return {"set": "deterministic", "seeds": [None], "samples_per_seed": 1, "samples": [None], "subset": False}
    if kind == "fresh":
        n = int(block["count"])
        return {"set": "fresh", "seeds": [int(block["seed"])], "samples_per_seed": n, "samples": list(range(n)),
                "subset": False}
    seeds, per_seed = REALIZATION_SETS[kind]
    chosen_seeds = [int(s) for s in block.get("seeds", seeds)]
    bad = [s for s in chosen_seeds if s not in seeds]
    if bad:
        raise InputError(f"seeds {bad} are not in the {kind} set {list(seeds)}", "$['realizations']['seeds']")
    samples = [int(s) for s in block.get("samples", range(per_seed))]
    bad = [s for s in samples if not 0 <= s < per_seed]
    if bad:
        raise InputError(f"sample indices {bad} outside 0..{per_seed - 1}", "$['realizations']['samples']")
    subset = len(chosen_seeds) < len(seeds) or len(samples) < per_seed
    return {"set": kind, "seeds": chosen_seeds, "samples_per_seed": per_seed, "samples": samples, "subset": subset}


def load_design_spec(spec: dict, where: str):
    import crax
    try:
        if "name" in spec:
            return crax.load_design(spec["name"])
        design = crax.load_design(spec["path"], beta=spec.get("beta"))
        return design
    except FileNotFoundError as exc:
        raise InputError(str(exc), where, kind="design_not_found") from exc


def design_label(spec: dict, design) -> str:
    return str(spec.get("label") or spec.get("name") or design.name)


def direction_of(angle: Optional[float], voigt=None):
    """Voigt direction of a rotated uniaxial strain, as :func:`crax.certify` builds it (0 is exactly x; other
    angles rounded to 6 decimals, the paper's rose convention)."""
    import crax
    if voigt is not None:
        return tuple(float(v) for v in crax.load_direction(voigt))
    if angle is None or float(angle) == 0.0:
        return (1.0, 0.0, 0.0)
    return crax.load_direction(float(angle), decimals=6)


def is_paper_model(problem, disorder) -> bool:
    import crax
    return problem == crax.Problem() and disorder == crax.Disorder()


def derived_quantities(problem, nx: int) -> dict:
    mat = problem.material
    lch = mat.characteristic_length
    ell = float(problem.phase_field_length)
    return {"characteristic_length": lch, "phase_field_length": ell,
            "phase_field_length_over_h": ell * nx / float(problem.width), "pfczm_a1": 4.0 * lch / (math.pi * ell),
            "strength_strain": mat.ft / mat.E}


# ---------------------------------------------------------------------------------------------------------------
# evaluation runner (the certification path of crax.certify, with histories, resumption and solver reuse)
# ---------------------------------------------------------------------------------------------------------------
class Runner:
    """Evaluates designs under one protocol, reusing solvers and realization fields across calls."""

    def __init__(self, problem, disorder, protocol: dict, realizations: dict, rows_path: Optional[Path] = None):
        self.problem = problem
        self.disorder = disorder
        self.protocol = protocol
        self.realizations = realizations
        self.rows_path = rows_path
        self._solvers: dict = {}
        self._fields: dict = {}
        self._done: dict = {}
        if rows_path is not None and rows_path.exists():
            for line in rows_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._done[self._key(row["design"], row["direction"], row["seed"], row["sample"])] = row

    @staticmethod
    def _key(name, direction, seed, sample):
        return (name, tuple(round(float(v), 12) for v in direction), seed, sample)

    def loading(self, direction):
        import crax
        p = self.protocol
        return crax.Loading(amplitude=float(p["max_strain"]), steps=int(p["load_steps"]),
                            sweeps=int(p["staggered_sweeps"]), direction=tuple(direction))

    def density(self, design):
        import crax
        native = dataclasses.replace(self.problem, specimen="periodic_cell")
        beta = self.protocol["beta"] if self.protocol.get("beta") else design.beta
        rho_native = crax.physical_density(design, native, beta=beta)
        factor = int(self.protocol["refinement"])
        rho = crax.upsample_block(rho_native, factor) if factor > 1 else rho_native
        return rho, float(np.mean(rho_native))

    def solver(self, nx: int, ny: int, direction):
        import crax
        key = (nx, ny, tuple(direction))
        if key not in self._solvers:
            prob = dataclasses.replace(self.problem, specimen="periodic_cell", nelx=nx, nely=ny)
            self._solvers[key] = crax.make_solver(prob, self.loading(direction))
        return self._solvers[key]

    def fields(self, seed, nx: int, ny: int):
        import crax
        key = (seed, nx, ny)
        if key not in self._fields:
            spec = self.realizations
            if spec["set"] == "fresh":
                prob = dataclasses.replace(self.problem, specimen="periodic_cell", nelx=nx, nely=ny)
                f = crax.realizations(prob, seed=int(seed), n_samples=int(spec["samples_per_seed"]),
                                      disorder=self.disorder)
                self._fields[key] = (np.asarray(f["strength_grid"]), np.asarray(f["toughness_grid"]))
            else:
                self._fields[key] = crax.certification_fields(int(seed), int(spec["samples_per_seed"]), nx, ny,
                                                              reference_grid=400, disorder=self.disorder)
        return self._fields[key]

    def run(self, name: str, design, angles, voigt=None, history: bool = False, keep_damage: bool = False,
            progress=None) -> list:
        """Rows of one design over ``angles`` (or one explicit Voigt direction) and the chosen realizations."""
        import crax
        nely, nelx = design.shape
        factor = int(self.protocol["refinement"])
        nx, ny = nelx * factor, nely * factor
        rho, phys = self.density(design)
        rows = []
        for angle in ([None] if voigt is not None else angles):
            direction = direction_of(angle, voigt)
            solver = self.solver(nx, ny, direction)
            for seed in self.realizations["seeds"]:
                for sample in self.realizations["samples"]:
                    key = self._key(name, direction, seed, sample)
                    if key in self._done and not history and not keep_damage:
                        rows.append(self._done[key])
                        continue
                    if seed is None:
                        realization = None
                    else:
                        s_grid, g_grid = self.fields(seed, nx, ny)
                        realization = (s_grid[sample], g_grid[sample])
                    t0 = time.time()
                    res = crax.simulate_density(rho, realization=realization, solver=solver)
                    row = {"design": name, "angle": None if angle is None else float(angle),
                           "direction": list(direction), "seed": seed, "sample": sample, "work": res.work,
                           "peak_stress": res.peak_stress, "strain_at_peak": res.strain_at_peak,
                           "final_max_damage": float(res.max_damage[-1]),
                           "damage_onset_strain": res.damage_onset_strain,
                           "cell_area": float(solver.width * solver.height), "solid_fraction": design.solid_fraction,
                           "physical_fraction": phys, "specific_divisor": design.specific_divisor,
                           "nx": int(nx), "ny": int(ny), "seconds": time.time() - t0}
                    if self.rows_path is not None:
                        with self.rows_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row) + "\n")
                    self._done[key] = row
                    if history:
                        row = dict(row, strain=res.strain.tolist(), reaction=res.reaction.tolist())
                    if keep_damage:
                        row = dict(row, damage=res.damage)
                    rows.append(row)
                    if progress is not None:
                        progress(row)
        return rows


def _progress(row: dict) -> None:
    angle = "-" if row["angle"] is None else f"{row['angle']:g}"
    _log(f"[crax] {row['design']} angle {angle} seed {row['seed']} sample {row['sample']}: "
         f"work {row['work']:.6g} peak {row['peak_stress']:.6g} ({row.get('seconds', 0.0):.1f} s)")


def per_area(row: dict, quantity: str, specific: bool) -> float:
    value = float(row[quantity]) / float(row["cell_area"])
    return value / float(row["specific_divisor"]) if specific else value


def summary_stat(values) -> dict:
    from scipy import stats as sst

    from .statistics import cvar50
    v = np.asarray(values, dtype=float)
    out = {"n": int(v.size), "mean": float(v.mean()) if v.size else None}
    if v.size >= 2:
        sd = float(v.std(ddof=1))
        half = float(sst.t.ppf(0.975, v.size - 1)) * sd / math.sqrt(v.size)
        out.update(sd=sd, cvar50=float(cvar50(v)), ci95=[out["mean"] - half, out["mean"] + half])
    else:
        out.update(sd=None, cvar50=out["mean"], ci95=None)
    return out


def write_csv(path: Path, rows: list) -> None:
    fields = [k for k in rows[0] if k not in ("strain", "reaction", "damage")]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()})


def prepare_output_dir(output: Optional[dict], resolved: dict) -> Optional[Path]:
    """Create the output directory; refuse one that holds rows of a different input."""
    if not output or not output.get("directory"):
        return None
    folder = Path(output["directory"])
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "resolved_input.json"
    key = {k: v for k, v in resolved.items() if k != "output"}
    if stamp.exists():
        previous = json.loads(stamp.read_text(encoding="utf-8"))
        if previous != key:
            raise InputError(f"{folder} holds results of a different input; use a new output.directory",
                             "$['output']['directory']")
    else:
        stamp.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    return folder


def physical_block(scale: Optional[dict], problem, summary: dict) -> Optional[dict]:
    if not scale:
        return None
    S = float(scale["youngs_modulus_pa"]) / float(problem.material.E)
    L = float(scale["cell_width_m"])
    out = {"stress_unit_pa": S, "cell_width_m": L,
           "characteristic_length_m": problem.material.characteristic_length * L,
           "phase_field_length_m": float(problem.phase_field_length) * L,
           "fracture_energy_j_per_m2": float(problem.material.Gc) * S * L,
           "tensile_strength_pa": float(problem.material.ft) * S}
    for key, unit in (("work", "j_per_m3"), ("specific_work", "j_per_m3"), ("peak_stress", "pa"),
                      ("specific_peak_stress", "pa")):
        if key in summary and summary[key].get("mean") is not None:
            out[f"{key}_mean_{unit}"] = summary[key]["mean"] * S
    return out


def envelope(command: str, resolved: dict, derived: dict, comparable: bool, warnings: list, t0: float) -> dict:
    import jax

    import crax
    devices = jax.devices()
    return {"command": command, "status": "ok", "crax_version": crax.__version__, "units": UNITS,
            "resolved_input": resolved, "derived": derived, "comparable_to_paper": bool(comparable),
            "warnings": warnings,
            "runtime": {"device": f"{devices[0].platform}:{getattr(devices[0], 'device_kind', '')}",
                        "jax_version": jax.__version__, "wall_seconds": time.time() - t0},
            "hardware_note": HARDWARE_NOTE}


def common_warnings(problem, protocol: dict, realizations: dict, nx: int) -> list:
    warnings = []
    ell_h = float(problem.phase_field_length) * nx / float(problem.width)
    if ell_h < 2.5:
        warnings.append(f"phase_field_length / element size = {ell_h:.2f} < 2.5: the crack band is under-resolved; "
                        "do not interpret these numbers")
    if protocol["name"] != "certification":
        warnings.append(f"protocol {protocol['name']!r} is not the certification protocol: absolute work is biased "
                        "(coarse load stepping overstates it); do not rank designs with it")
    if realizations["set"] == "fresh" and realizations["seeds"][0] in OPTIMIZATION_SEEDS:
        warnings.append("seed 12345 / 7 is the optimization stream / monitor set; results on it are not held out")
    if realizations["subset"]:
        warnings.append("a subset of the held-out realizations: exploratory, not a certification")
    return warnings


def peak_warnings(rows: list) -> list:
    late = [r for r in rows if "strain" in r and r["strain"] and r["strain_at_peak"] >= r["strain"][-1]]
    if late:
        return [f"{len(late)} realization(s) peak at the end of the strain window: their work is truncated by it"]
    return []


# ---------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------
def cmd_simulate(data: dict, warnings: list) -> dict:
    import crax
    t0 = time.time()
    problem = build_problem(data["model"])
    disorder = build_disorder(data.get("disorder"))
    protocol = resolve_protocol(data["protocol"])
    realizations = resolve_realizations(data["realizations"])
    loading = data["loading"]
    design = load_design_spec(data["design"], "$['design']")
    name = design_label(data["design"], design)
    output = dict({"history": True, "fields": "none"}, **(data.get("output") or {}))
    resolved = dict(data, model=crax.to_dict(problem), disorder=crax.to_dict(disorder), protocol=protocol,
                    realizations=realizations, output=output)
    folder = prepare_output_dir(output, resolved)
    nely, nelx = design.shape
    nx = nelx * int(protocol["refinement"])
    warnings += common_warnings(problem, protocol, realizations, nx)
    runner = Runner(problem, disorder, protocol, realizations)
    angle = loading.get("direction_deg")
    voigt = loading.get("direction")
    keep_damage = output["fields"] != "none" and folder is not None
    rows = runner.run(name, design, [angle], voigt=voigt, history=True, keep_damage=keep_damage, progress=_progress)
    warnings += peak_warnings(rows)
    artifacts = {}
    if keep_damage:
        path = folder / "final_damage.npz"
        np.savez_compressed(path, **{f"seed{r['seed']}_sample{r['sample']}": r["damage"] for r in rows})
        artifacts["final_damage"] = str(path)
    results = []
    for r in rows:
        item = {"seed": r["seed"], "sample": r["sample"], "direction_deg": r["angle"], "direction": r["direction"],
                "work": per_area(r, "work", False), "specific_work": per_area(r, "work", True),
                "peak_stress": per_area(r, "peak_stress", False),
                "specific_peak_stress": per_area(r, "peak_stress", True), "strain_at_peak": r["strain_at_peak"],
                "damage_onset_strain": None if r["damage_onset_strain"] < 0 else r["damage_onset_strain"],
                "final_max_damage": r["final_max_damage"]}
        if output["history"]:
            item["history"] = {"strain": r["strain"],
                               "stress": (np.asarray(r["reaction"]) / r["cell_area"]).tolist()}
        results.append(item)
    summary = {k: summary_stat([x[k] for x in results])
               for k in ("work", "specific_work", "peak_stress", "specific_peak_stress")}
    direction = rows[0]["direction"]
    # pre-damage modulus |R(e1)| / e1 on the native grid; R is per cell, so divide by the cell area (width 1)
    modulus = crax.stiffness(design, problem, direction=tuple(direction)) / (float(problem.width) ** 2 * nely / nelx)
    comparable = (is_paper_model(problem, disorder) and protocol["name"] == "certification"
                  and realizations["set"].startswith("certification") and not realizations["subset"])
    out = envelope("simulate", resolved, derived_quantities(problem, nx), comparable, warnings, t0)
    out.update(design={"label": name, "solid_fraction": design.solid_fraction,
                       "specific_divisor": design.specific_divisor, "native_shape": [nelx, nely],
                       "evaluated_shape": [rows[0]["nx"], rows[0]["ny"]], "cell_area": rows[0]["cell_area"]},
               stiffness={"pre_damage_modulus": modulus,
                          "note": "|R(e1)|/e1 at e1 = 1e-3 on the native grid, per unit cell area"},
               realizations=results, summary=summary, artifacts=artifacts)
    phys = physical_block(data.get("physical_scale"), problem, summary)
    if phys:
        out["physical"] = phys
    return out


def rose_arrays(rows: list, name: str, angles, quantity: str, specific: bool = True, raw: bool = False
                ) -> np.ndarray:
    """(n_directions, n_realizations) values of one design, realizations ordered by (seed, sample): per unit cell
    area (and per unit solid volume if ``specific``), or the raw values of the rows (``raw``)."""
    out = []
    for angle in angles:
        sel = sorted((r for r in rows if r["design"] == name and r["angle"] == float(angle)),
                     key=lambda r: (r["seed"] if r["seed"] is not None else -1, r["sample"] or 0))
        out.append([float(r[quantity]) if raw else per_area(r, quantity, specific) for r in sel])
    return np.asarray(out, dtype=float)


def _d_computable(Y: np.ndarray) -> bool:
    return Y.ndim == 2 and Y.shape[0] >= 2 and Y.shape[1] >= 2 and bool(np.all(Y > 0))


def rose_statistics(rows: list, labels: list, angles, stats_cfg: dict, unpaired=(), rng=None) -> tuple:
    """Directional statistics of several designs over one rose, with the estimators and random streams of the
    paper's analysis (``crax.statistics``; ``reproduce/analyze_roses.py``).

    Returns ``(blocks, dd)``: ``blocks[label]`` = ``{"specific_work": {...}, "specific_peak_stress": {...}}``
    (omnidirectional mean, worst direction, swing, noise-corrected cv with interval, CVaR_0.5 over all simulations,
    D with interval) and ``dd`` the output of :func:`crax.statistics.direction_dependence_contrasts` for the first
    label against the others (None when D cannot be computed). The cv bootstraps draw from ``rng`` (default: a new
    stream of ``random_seed``) in label order, as the paper's profiles did before the comparisons on the same
    stream; D draws from its own stream, ``direction_dependence_seed``.
    """
    from . import statistics as S

    cfg = dict(STATISTICS_DEFAULTS, **stats_cfg)
    rng = np.random.default_rng(int(cfg["random_seed"])) if rng is None else rng
    blocks, raw = {}, {}
    for label in labels:
        W = rose_arrays(rows, label, angles, "work")                       # specific work per unit area
        P = rose_arrays(rows, label, angles, "peak_stress", specific=False)  # peak stress per unit area
        Ps = rose_arrays(rows, label, angles, "peak_stress")                # specific peak stress
        if W.shape[0] >= 2 and W.shape[1] >= 2:
            prof = S.rose_profile(W, P, rng, int(cfg["cv_resamples"]), angles=[float(a) for a in angles])
        else:
            prof = None
        work = {"omnidirectional_mean": float(W.mean()), "omnidirectional_cvar50": float(S.cvar50(W.ravel())),
                "direction_means": W.mean(1).tolist(), "worst_direction_deg": float(angles[int(W.mean(1).argmin())]),
                "worst_direction_mean": float(W.mean(1).min()),
                "swing": prof["swing"] if prof else None, "cv": prof["cv"] if prof else None,
                "cv_ci95": prof["cv_ci"] if prof else None}
        pm = Ps.mean(1)
        peak = {"omnidirectional_mean": float(Ps.mean()), "omnidirectional_cvar50": float(S.cvar50(Ps.ravel())),
                "direction_means": pm.tolist(), "worst_direction_deg": float(angles[int(pm.argmin())]),
                "worst_direction_mean": float(pm.min()),
                "swing": prof["peak_swing"] if prof else None, "cv": prof["peak_cv"] if prof else None,
                "cv_ci95": prof["peak_cv_ci"] if prof else None}
        blocks[label] = {"specific_work": work, "specific_peak_stress": peak}
        Yw = rose_arrays(rows, label, angles, "work", raw=True)             # D is scale-free: raw values
        Yp = rose_arrays(rows, label, angles, "peak_stress", raw=True)
        if _d_computable(Yw) and _d_computable(Yp):
            raw[label] = (Yw, Yp)
    dd = None
    if labels and labels[0] in raw:
        dd = S.direction_dependence_contrasts(raw, labels[0], [lb for lb in labels[1:] if lb in raw],
                                              unpaired=[lb for lb in raw if lb in set(unpaired)],
                                              n_resamples=int(cfg["direction_dependence_resamples"]),
                                              rng=np.random.default_rng(int(cfg["direction_dependence_seed"])),
                                              angles=[float(a) for a in angles])
    for label, block in blocks.items():
        for q, key in (("work", "specific_work"), ("peak", "specific_peak_stress")):
            d = dd["designs"][q].get(label) if dd else None
            block[key].update(D=d["D"] if d else None, D2_untruncated=d["D2"] if d else None,
                              D_ci95=d["D_ci95"] if d else None, D_ub95_one_sided=d["D_ub95_one_sided"] if d else None,
                              noise_floor_D=d["noise_floor_D"] if d else None)
    return blocks, dd


def cmd_evaluate(data: dict, warnings: list) -> dict:
    import crax
    t0 = time.time()
    problem = build_problem(data["model"])
    disorder = build_disorder(data.get("disorder"))
    protocol = resolve_protocol(data["protocol"])
    realizations = resolve_realizations(data["realizations"])
    angles = [float(a) for a in data.get("directions_deg", crax.ROSE_ANGLES)]
    stats_cfg = dict(STATISTICS_DEFAULTS, **(data.get("statistics") or {}))
    design = load_design_spec(data["design"], "$['design']")
    name = design_label(data["design"], design)
    output = dict(data.get("output") or {})
    resolved = dict(data, model=crax.to_dict(problem), disorder=crax.to_dict(disorder), protocol=protocol,
                    realizations=realizations, directions_deg=angles, statistics=stats_cfg, output=output)
    folder = prepare_output_dir(output, resolved)
    nely, nelx = design.shape
    nx = nelx * int(protocol["refinement"])
    warnings += common_warnings(problem, protocol, realizations, nx)
    runner = Runner(problem, disorder, protocol, realizations, rows_path=folder / "rows.jsonl" if folder else None)
    rows = runner.run(name, design, angles, progress=_progress)
    C = crax.homogenized_stiffness(design, problem)
    directions = []
    for angle in angles:
        sel = [r for r in rows if r["angle"] == angle]
        directions.append({"direction_deg": angle,
                           "specific_work": summary_stat([per_area(r, "work", True) for r in sel]),
                           "specific_peak_stress": summary_stat([per_area(r, "peak_stress", True) for r in sel]),
                           "youngs_modulus": crax.directional_modulus(C, angle, kind="stress")})
    moduli = np.array([d["youngs_modulus"] for d in directions])
    logm = np.log(moduli)
    rectangular = design.shape[0] != design.shape[1]       # own realizations: the unpaired bootstrap stream of D
    blocks, _ = rose_statistics(rows, [name], angles, stats_cfg, unpaired=[name] if rectangular else ())
    rose = {"specific_work": blocks[name]["specific_work"],
            "specific_peak_stress": blocks[name]["specific_peak_stress"],
            "youngs_modulus": {"D": float(np.sqrt(np.mean((logm - logm.mean()) ** 2))),
                               "swing": float(moduli.max() / moduli.min()),
                               "note": "deterministic; homogenized undamaged cell on the native grid, uniaxial stress"},
            "paired_across_directions": True}
    if rose["specific_work"]["D"] is None:
        warnings.append("D needs at least two directions and two realizations with positive values")
    artifacts = {}
    if folder is not None:
        write_csv(folder / "rows.csv", rows)
        artifacts["table"] = str(folder / "rows.csv")
    comparable = (is_paper_model(problem, disorder) and protocol["name"] == "certification"
                  and realizations["set"] == "certification_rose" and not realizations["subset"]
                  and angles == [float(a) for a in crax.ROSE_ANGLES])
    out = envelope("evaluate", resolved, derived_quantities(problem, nx), comparable, warnings, t0)
    out.update(design={"label": name, "solid_fraction": design.solid_fraction,
                       "specific_divisor": design.specific_divisor, "native_shape": [nelx, nely]},
               directions=directions, rose=rose, artifacts=artifacts)
    return out


def recipe_from_input(data: dict):
    """``crax.Recipe`` from the friendly fields of an optimize input (or from ``recipe_file``)."""
    import crax
    if "recipe_file" in data:
        try:
            recipe = crax.load_recipe(data["recipe_file"])
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise InputError(f"cannot read recipe_file: {exc}", "$['recipe_file']") from exc
        if "max_iterations" in data.get("optimizer", {}):
            recipe = dataclasses.replace(recipe, max_iterations=int(data["optimizer"]["max_iterations"]))
        if (data.get("gradient") or {}).get("sequential_batch"):
            recipe = dataclasses.replace(recipe, sequential_batch=True)
        return recipe
    disc = dict({"resolution": 100, "max_strain": 0.02, "load_steps": 20, "staggered_sweeps": 2},
                **(data.get("discretization") or {}))
    model = dict(data["model"])
    grad = data.get("gradient") or {}
    proj = data.get("projection") or {}
    cons = data.get("constraints") or {}
    lv = cons.get("local_volume")
    if "differentiation" not in model and "mode" in grad:
        model["differentiation"] = grad["mode"]
    if "ste_temperature" not in model and "straight_through_temperature" in grad:
        model["ste_temperature"] = grad["straight_through_temperature"]
    if "rematerialize" in grad:
        model["remat_load_steps"] = bool(grad["rematerialize"])
    sequential = bool(grad.get("sequential_batch", False))
    if "radius_elements" in (data.get("filter") or {}):
        model["filter_radius"] = data["filter"]["radius_elements"]
    if "eta" in proj:
        model["projection_threshold"] = proj["eta"]
    if lv and "radius_elements" in lv:
        model["local_volume_radius"] = lv["radius_elements"]
    problem = build_problem(model)
    problem = dataclasses.replace(problem, nelx=int(disc["resolution"]), nely=None)
    load = data["loading"]
    kwargs: dict[str, Any] = {}
    if load["type"] == "uniaxial_strain":
        direction = crax.load_direction(float(load.get("direction_deg", 0.0)))
        kwargs["load_mode"] = "fixed"
    elif load["type"] == "random_direction":
        direction = (1.0, 0.0, 0.0)
        kwargs["load_mode"] = "random_angle"
    else:
        direction = (1.0, 0.0, 0.0)
        kwargs.update(load_mode="preset_worst", load_cases=tuple(load["load_cases"]))
    loading = crax.Loading(amplitude=float(disc["max_strain"]), steps=int(disc["load_steps"]),
                           sweeps=int(disc["staggered_sweeps"]), direction=direction)
    obj = data.get("objective") or {}
    risk = obj.get("risk") or {}
    if "quantity" in obj:
        kwargs["objective"] = obj["quantity"]
    if risk.get("measure") == "mean":
        kwargs["cvar_fraction"] = 1.0
    elif "alpha" in risk:
        kwargs["cvar_fraction"] = float(risk["alpha"])
    for src, dst in (("batch_size", "batch_size"), ("grey_penalty", "gray_weight")):
        if src in obj:
            kwargs[dst] = obj[src]
    if sequential:            # differentiate the realizations one at a time: same loss and gradient, less memory
        kwargs["sequential_batch"] = True
    if "volume_fraction" in cons:
        kwargs["volume_fraction"] = float(cons["volume_fraction"])
    if lv:
        kwargs["local_volume_min"] = float(lv.get("min_density", 0.15))
        for src, dst in (("pnorm", "local_volume_pnorm"), ("penalty_weight", "local_volume_weight")):
            if src in lv:
                kwargs[dst] = float(lv[src])
    for src, dst in (("beta_start", "beta_start"), ("beta_factor", "beta_factor"), ("beta_max", "beta_max"),
                     ("max_stage_iterations", "gate_max_iterations"), ("slope_cap_fraction", "slope_cap")):
        if src in proj:
            kwargs[dst] = proj[src]
    opt = data.get("optimizer") or {}
    for src, dst in (("move_limit", "move_limit"), ("max_iterations", "max_iterations")):
        if src in opt:
            kwargs[dst] = opt[src]
    seeds = data.get("random_seeds") or {}
    for src, dst in (("stream", "optimization_seed"), ("monitor", "monitor_seed")):
        if src in seeds:
            kwargs[dst] = int(seeds[src])
    init = data.get("initial_design") or {"type": "uniform_with_dip"}
    if init["type"] == "uniform":
        kwargs["initial_dip_amplitude"] = 0.0
    elif init["type"] == "uniform_with_dip" and "dip_amplitude" in init:
        kwargs["initial_dip_amplitude"] = float(init["dip_amplitude"])
    try:
        return crax.Recipe(problem=problem, loading=loading, disorder=build_disorder(data.get("disorder")), **kwargs)
    except (TypeError, ValueError) as exc:
        raise InputError(str(exc), "$") from exc


def binarize(result, rule: str) -> np.ndarray:
    threshold = 0.01 if rule == "support" else 0.5
    return (np.asarray(result.physical_density) > threshold).astype(np.float64)


def cmd_optimize(data: dict, warnings: list) -> dict:
    import crax
    t0 = time.time()
    recipe = recipe_from_input(data)
    output = dict({"resume": True, "binarization": "support"}, **data["output"])
    folder = Path(output["directory"])
    folder.mkdir(parents=True, exist_ok=True)
    init = data.get("initial_design") or {}
    if init.get("type") == "design":
        start = load_design_spec(init["design"], "$['initial_design']['design']")
        path = folder / "initial_design.npy"
        np.save(path, start.x)
        recipe = dataclasses.replace(recipe, initial_design=str(path))
    resolved = {"recipe": crax.to_dict(recipe), "output": output}
    stamp = folder / "recipe.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != resolved["recipe"]:
        raise InputError(f"{folder} holds a run of a different recipe; use a new output.directory",
                         "$['output']['directory']")
    crax.save_json(recipe, stamp)
    nx = recipe.problem.nelx
    ell_h = float(recipe.problem.phase_field_length) * nx / float(recipe.problem.width)
    if ell_h < 2.5:
        warnings.append(f"phase_field_length / element size = {ell_h:.2f} < 2.5: under-resolved crack band")
    if recipe.problem.remat_load_steps:
        warnings.append("rematerialization can turn rounding into order-one gradient errors (active-set flips)")

    def progress(row):
        if row["iteration"] % 10 == 0 or row["iteration"] < 3:
            _log(f"[crax] iteration {row['iteration']} beta {row['beta']:.3g} objective "
                 f"{row.get('batch_mean_objective')} grey {row['gray_fraction']:.4f} ({row['seconds']:.0f} s)")

    result = crax.optimize(recipe, output_dir=folder, progress=progress, resume=bool(output["resume"]))
    binary = binarize(result, output["binarization"])
    design = crax.Design(binary, beta=1024.0, name=folder.name)
    design_dir = folder / "design"
    crax.save_design(design, design_dir, kind="optimized", solid_fraction_binary=float(binary.mean()),
                     specific_value_divisor=float(binary.mean()),
                     binarization={"rule": output["binarization"], "threshold": 0.01 if output["binarization"] ==
                                   "support" else 0.5, "final_beta": result.beta},
                     optimized_beta=result.optimized_beta, termination=result.termination,
                     phase_field_length=float(recipe.problem.phase_field_length), recipe=crax.to_dict(recipe))
    np.save(design_dir / "unbinarized_variables.npy", result.x)
    np.save(design_dir / "unbinarized_physical_density.npy", result.physical_density)
    last = result.history[-1] if result.history else {}
    out = envelope("optimize", resolved, derived_quantities(recipe.problem, nx), False, warnings, t0)
    out.update(design={"path": str(design_dir), "solid_fraction": float(binary.mean()),
                       "binarization": output["binarization"]},
               iterations_completed=result.iterations, termination=result.termination,
               final={"beta": result.optimized_beta, "final_projection_beta": result.beta,
                      "grey_fraction": last.get("gray_fraction"), "volume_fraction": last.get("volume"),
                      "objective": last.get("batch_mean_objective"),
                      "local_volume_shortfall": last.get("local_volume_shortfall")},
               history=str(folder / "history.json"), certified=False,
               next_step="certify design.path (crax certify) before comparing it with any other design")
    return out


def _holm_in_place(entries: list) -> None:
    """Holm adjustment across references of one statistic (entries without a p value get None)."""
    import crax
    valid = [e for e in entries if e.get("p") is not None]
    for e in entries:
        e["p_holm"] = None
    for e, adj in zip(valid, crax.holm([e["p"] for e in valid])):
        e["p_holm"] = float(adj)


def _comparison_entry(c: dict, with_ci: bool = True) -> dict:
    return {"rel": c["rel"], "ci95": c["ci"] if with_ci else None, "p": c["p"]}


def certify_statistics(rows: list, name: str, references: list, mode: str, angles, stats_cfg: dict) -> tuple:
    """Per-design summaries and comparisons of ``crax certify`` from its rows.

    ``references`` is a list of ``(label, paired)``. The estimators and random streams are those of the paper's
    analysis: uniaxial mode as ``reproduce/analyze_certification.py`` (:func:`crax.paired_comparison` /
    :func:`crax.unpaired_comparison` of specific work over the references in order, on one stream, realizations
    ordered by seed and sample as text; then the peak stress), rose mode as ``reproduce/analyze_roses.py``
    (:func:`crax.statistics.rose_profile` of every design, :func:`crax.statistics.omnidirectional_comparison` of
    specific work against every reference, then of specific peak stress, on one stream; D and its contrasts from
    :func:`crax.statistics.direction_dependence_contrasts` on its own stream). With the paper's rows, design and
    reference order these functions reproduce the paper's numbers exactly. p values are Holm-adjusted across the
    references within each statistic (and across references x quantities for the D contrasts).
    """
    import crax
    from . import statistics as S

    cfg = dict(STATISTICS_DEFAULTS, **stats_cfg)
    n_res = int(cfg["bootstrap_resamples"])
    labels = [name] + [lb for lb, _ in references]
    designs_out, comparisons = {}, []
    if mode == "uniaxial":
        rng = np.random.default_rng(int(cfg["random_seed"]))

        def vals(lbl, q):
            sel = sorted((r for r in rows if r["design"] == lbl), key=lambda r: (str(r["seed"]), str(r["sample"])))
            return np.array([per_area(r, q, True) for r in sel])

        for lbl in labels:
            designs_out[lbl] = {"specific_work": summary_stat(vals(lbl, "work")),
                                "specific_peak_stress": summary_stat(vals(lbl, "peak_stress"))}
        results = {}
        for q in ("work", "peak_stress"):           # specific work of every reference first: the paper's stream
            for lbl, paired in references:
                fn = crax.paired_comparison if paired else crax.unpaired_comparison
                results[(lbl, q)] = fn(vals(name, q), vals(lbl, q), n_resamples=n_res, rng=rng)
        for lbl, paired in references:
            work, peak = results[(lbl, "work")], results[(lbl, "peak_stress")]
            comparisons.append({
                "reference": lbl, "paired": paired, "n": work["n"],
                "mean_specific_work": dict(_comparison_entry(work["mean"]), won=work.get("won")),
                "cvar50_specific_work": dict(_comparison_entry(work["cvar50"]), won=work.get("won")),
                "mean_specific_peak_stress": dict(_comparison_entry(peak["mean"]), won=peak.get("won"))})
        for key in ("mean_specific_work", "cvar50_specific_work", "mean_specific_peak_stress"):
            _holm_in_place([c[key] for c in comparisons])
        return designs_out, comparisons

    unpaired = [lb for lb, paired in references if not paired]
    rng = np.random.default_rng(int(cfg["random_seed"]))
    blocks, dd = rose_statistics(rows, labels, angles, cfg, unpaired=unpaired, rng=rng)   # cv bootstraps first
    for lbl in labels:
        designs_out[lbl] = {"rose_specific_work": blocks[lbl]["specific_work"],
                            "rose_specific_peak_stress": blocks[lbl]["specific_peak_stress"]}
    results = {}                                   # then the comparisons, on the same stream
    for q, quantity in (("specific_work", "work"), ("specific_peak_stress", "peak_stress")):
        Ya = rose_arrays(rows, name, angles, quantity)
        for lbl, paired in references:
            results[(lbl, q)] = S.omnidirectional_comparison(Ya, rose_arrays(rows, lbl, angles, quantity),
                                                             paired=paired, n_resamples=n_res, rng=rng)
    hol = dict(zip(dd["multiplicity"]["keys"], dd["multiplicity"]["holm"])) if dd else {}
    for lbl, paired in references:
        entry = {"reference": lbl, "paired": paired, "n": None}
        for q, dq in (("specific_work", "work"), ("specific_peak_stress", "peak")):
            c = results[(lbl, q)]
            block = {"mean": _comparison_entry(c["omni_mean"]), "cvar50": _comparison_entry(c["cvar50_all"]),
                     # no interval for the worst direction: its percentile bootstrap is biased by the minimum
                     "worst_direction": _comparison_entry(c["worst"], with_ci=False)}
            con = dd["contrasts"][dq].get(lbl) if dd else None
            if con is not None:
                block["direction_dependence"] = {
                    "D_design": con["D_design"], "D_reference": con["D_ref"], "delta_D2": con["delta"],
                    "delta_D2_ci95": con["delta_ci95"], "ratio": con["ratio"], "ratio_ci95": con["ratio_ci95"],
                    "ratio_ub95_one_sided": con["ratio_ub95_one_sided"],
                    "p_one_sided_design_smaller": con["p_one_sided"],
                    "p_holm": hol.get(f"{dq}|{lbl}")}
            entry[q] = block
        na = rose_arrays(rows, name, angles, "work").shape[1]
        nb = rose_arrays(rows, lbl, angles, "work").shape[1]
        entry["n"] = na if paired else [na, nb]
        comparisons.append(entry)
    for q in ("specific_work", "specific_peak_stress"):
        for stat in ("mean", "cvar50", "worst_direction"):
            _holm_in_place([c[q][stat] for c in comparisons])
    return designs_out, comparisons


def cmd_certify(data: dict, warnings: list) -> dict:
    import crax
    t0 = time.time()
    model = data.get("model") or {"phase_field_length": 0.025}
    problem = build_problem(model)
    disorder = build_disorder(data.get("disorder"))
    mode = data["mode"]
    if data.get("protocol") is not None:
        protocol = resolve_protocol(data["protocol"])
    else:
        protocol = dict(PROTOCOLS["certification"], name="certification")
    default_set = "certification_uniaxial" if mode == "uniaxial" else "certification_rose"
    realizations = resolve_realizations(data.get("realizations") or {"set": default_set})
    if realizations["set"] in ("deterministic", "fresh"):
        raise InputError("certify runs on held-out realization sets only", "$['realizations']['set']")
    angles = [float(data.get("direction_deg", 0.0))] if mode == "uniaxial" else [float(a) for a in crax.ROSE_ANGLES]
    stats_cfg = dict(STATISTICS_DEFAULTS, **(data.get("statistics") or {}))
    output = dict(data.get("output") or {})
    design = load_design_spec(data["design"], "$['design']")
    name = design_label(data["design"], design)
    refs_in = data["references"]
    ref_specs = [{"name": k} for k in PRESETS[refs_in["preset"]]] if isinstance(refs_in, dict) else list(refs_in)
    references = []
    for i, spec in enumerate(ref_specs):
        ref = load_design_spec(spec, f"$['references'][{i}]")
        label = design_label(spec, ref)
        if label != name:
            references.append((label, ref))
    resolved = dict(data, model=crax.to_dict(problem), disorder=crax.to_dict(disorder), protocol=protocol,
                    realizations=realizations, references=[{"label": n} for n, _ in references],
                    statistics=stats_cfg, output=output)
    folder = prepare_output_dir(output, resolved)
    nely, nelx = design.shape
    nx = nelx * int(protocol["refinement"])
    warnings += common_warnings(problem, protocol, realizations, nx)
    runner = Runner(problem, disorder, protocol, realizations, rows_path=folder / "rows.jsonl" if folder else None)
    rows = []
    for label, d in [(name, design)] + references:
        rows += runner.run(label, d, angles, progress=_progress)
    pairing = [(label, tuple(ref.shape) == tuple(design.shape)) for label, ref in references]
    stats, comparisons = certify_statistics(rows, name, pairing, mode, angles, stats_cfg)
    designs_out = []
    for label, d in [(name, design)] + references:
        designs_out.append(dict({"label": label, "solid_fraction": d.solid_fraction,
                                 "specific_divisor": d.specific_divisor, "native_shape": [d.shape[1], d.shape[0]]},
                                **stats[label]))
    artifacts = {}
    if folder is not None:
        write_csv(folder / "rows.csv", rows)
        artifacts["table"] = str(folder / "rows.csv")
    comparable = (is_paper_model(problem, disorder) and protocol["name"] == "certification"
                  and not realizations["subset"] and realizations["set"] == default_set)
    out = envelope("certify", resolved, derived_quantities(problem, nx), comparable, warnings, t0)
    out.update(mode=mode, designs=designs_out, comparisons=comparisons, artifacts=artifacts)
    return out


HANDLERS = {"simulate": cmd_simulate, "evaluate": cmd_evaluate, "optimize": cmd_optimize, "certify": cmd_certify}
HELP = {"simulate": "one design along one direction, with stress-strain histories",
        "evaluate": "one design over a set of directions: rose, swing, worst direction, D",
        "optimize": "fracture topology optimization; writes a binarized design folder",
        "certify": "a design against reference designs under the certification protocol, paired statistics"}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def run(command: str, data: dict) -> dict:
    """Validate and run one command; returns the output dict (raises :class:`InputError` on invalid input)."""
    if data.get("command", command) != command:
        raise InputError(f"input is for {data.get('command')!r}, not {command!r}", "$['command']")
    warnings = validate(command, data)
    return _jsonable(HANDLERS[command](data, warnings))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="crax", description="CRAX JSON command line (see agents/AGENTS.md).")
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    sub = parser.add_subparsers(dest="command")
    for name in COMMANDS:
        p = sub.add_parser(name, help=HELP[name])
        p.add_argument("input", help="input JSON file, or - for standard input")
        p.add_argument("--output", help="also write the result JSON to this file")
        p.add_argument("--validate-only", action="store_true", help="validate the input and exit")
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__
        print(__version__)
        return 0
    if args.command is None:
        parser.print_help(sys.stderr)
        return 1
    try:
        text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        data = json.loads(text)
        if not isinstance(data, dict):
            raise InputError("the input must be a JSON object", "$")
        if args.validate_only:
            result = {"command": args.command, "status": "ok", "valid": True,
                      "warnings": validate(args.command, data)}
        else:
            result = run(args.command, data)
        code = 0
    except (OSError, json.JSONDecodeError) as exc:
        result, code = {"command": args.command, "status": "error",
                        "error": {"type": "validation", "message": f"cannot read input: {exc}", "path": "$"}}, 1
    except InputError as exc:
        result, code = {"command": args.command, "status": "error",
                        "error": {"type": exc.kind, "message": str(exc), "path": exc.path}}, 1
    except Exception as exc:  # noqa: BLE001 - every failure is reported as JSON
        message = f"{type(exc).__name__}: {exc}"
        kind = "out_of_memory" if "RESOURCE_EXHAUSTED" in message or "out of memory" in message.lower() else "runtime"
        _log(traceback.format_exc())
        result, code = {"command": args.command, "status": "error", "error": {"type": kind, "message": message}}, 2
    text = json.dumps(result, indent=2)
    print(text)
    if getattr(args, "output", None):
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
