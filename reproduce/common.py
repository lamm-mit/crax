"""Shared helpers of the reproduction scripts: repository paths, configuration readers, quick mode, output files.

Every reproduction script builds its physics from the files in ``configs/`` through the readers below, so the
phase-field length, the material, the floors, the disorder model and the load program of each result are read from
one place and passed to ``crax`` explicitly. :func:`problem_from_config` refuses a configuration without
``phase_field.phase_field_length``: the length is a model parameter and is never derived from the mesh.

Outputs go to ``reproduce/results/<name>/`` (not versioned). ``--quick`` runs a script at a tiny resolution on one
realization so that it finishes on a CPU in minutes; its numbers only show that the pipeline runs.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:          # run from a checkout without installing the package
    sys.path.insert(0, str(REPO))

import crax  # noqa: E402

CONFIGS = REPO / "configs"
DESIGNS = REPO / "designs"
DATA = REPO / "data"
RESULTS = Path(os.environ.get("CRAX_REPRODUCE_RESULTS", REPO / "reproduce" / "results"))

#: Uniaxially optimized designs certified along x (SI Tables S5, S6) and the references they are compared with,
#: in the order of the paper's statistics (this order fixes the shared random stream of the bootstrap).
CERTIFICATION_ANCHORS = ("crax_wu", "crax_wu_lv")
CERTIFICATION_REFERENCES = ("running_bond", "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku",
                            "simp_komega", "regular_hexagon")
#: Running bond loaded along its bricks (phi = 90 deg), 48 realizations (2026-11-09). Compared after both anchors'
#: CERTIFICATION_REFERENCES so every earlier estimate keeps its random draws; Holm is over the eight references.
CERTIFICATION_EXTRA = ("running_bond_phi90",)
#: Designs of the 12-direction roses (SI Tables S14-S16), in the order of the paper's statistics.
ROSE_DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "crax_womega_exact_adjoint", "running_bond",
                "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega", "regular_hexagon")
#: Designs of the main paper (Fig. 2c gallery).
PAPER_DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "crax_mwomega", "simp_ku", "simp_ku_lv", "simp_komega",
                 "running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam")
OPTIMIZED_DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "crax_mwomega", "simp_ku", "simp_ku_lv", "simp_komega")


# ---------------------------------------------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------------------------------------------
_T0 = time.time()


def log(*parts) -> None:
    print(f"[{time.time() - _T0:8.1f} s]", *parts, flush=True)


def paper_name(key: str) -> str:
    """Paper name of a design key (``designs/index.json``), else the key."""
    if key == "running_bond_phi90":
        return "running bond, phi = 90 deg"
    index = getattr(paper_name, "_index", None)
    if index is None:
        index = {}
        path = DESIGNS / "index.json"
        if path.exists():
            index = {d["key"]: d.get("paper_name", d["key"]) for d in json.loads(path.read_text(encoding="utf-8"))}
        paper_name._index = index
    return index.get(key, key)


def output_dir(name: str, quick: bool = False) -> Path:
    """``reproduce/results/<name>[_quick]/`` (created)."""
    path = RESULTS / (f"{name}_quick" if quick else name)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, obj) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.floating, float)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    Path(path).write_text(json.dumps(clean(obj), indent=1) + "\n", encoding="utf-8")


def read_rows(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class RowWriter:
    """Append-only CSV writer that flushes every row and skips rows already present (resumable runs)."""

    def __init__(self, path: Path, fields: Sequence[str], key_fields: Sequence[str]):
        self.path, self.fields, self.key_fields = Path(path), list(fields), list(key_fields)
        self.done = set()
        if self.path.exists():
            for r in read_rows(self.path):
                self.done.add(tuple(str(r[k]) for k in self.key_fields))
        new = not self.path.exists()
        self.fh = open(self.path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=self.fields, extrasaction="ignore")
        if new:
            self.writer.writeheader()
            self.fh.flush()

    def has(self, **key) -> bool:
        return tuple(str(key[k]) for k in self.key_fields) in self.done

    def write(self, row: dict) -> None:
        self.writer.writerow(row)
        self.fh.flush()
        self.done.add(tuple(str(row[k]) for k in self.key_fields))

    def close(self) -> None:
        self.fh.close()


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the options shared by every script."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true",
                   help="tiny resolution, one realization, few load steps: a CPU smoke test of the pipeline")
    p.add_argument("--out", type=Path, default=None, help="output folder (default reproduce/results/<name>)")
    return p


def device_summary() -> str:
    import jax
    return ", ".join(f"{d.platform}:{d.device_kind}" for d in jax.devices())


# ---------------------------------------------------------------------------------------------------------------
# configuration readers
# ---------------------------------------------------------------------------------------------------------------
def load_config(name_or_path) -> dict:
    """A configuration file: a path, or the name of a file in ``configs/evaluation/`` (without ``.json``)."""
    path = Path(name_or_path)
    if not path.exists():
        path = CONFIGS / "evaluation" / f"{name_or_path}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def material_from_config(material: dict, floors: Optional[dict] = None, interpolation: Optional[dict] = None
                         ) -> crax.Material:
    """``crax.Material`` from a ``material`` block (``E0, nu, G0, f0``) and the floors (``E_min_ratio``,
    ``Gc_min_ratio``, ``ft_min_ratio``) of a ``floors`` or ``interpolation`` block."""
    base = crax.Material()
    fl = dict(interpolation or {})
    fl.update(floors or {})
    exponents = {float(fl[k]) for k in ("penal_E", "penal_Gc", "penal_ft") if k in fl}
    if len(exponents) > 1:
        raise ValueError(f"different SIMP exponents {exponents} are not supported")
    return crax.Material(
        E=float(material.get("E0", base.E)), nu=float(material.get("nu", base.nu)),
        Gc=float(material.get("G0", base.Gc)), ft=float(material.get("f0", base.ft)),
        E_min_ratio=float(fl.get("E_min_ratio", base.E_min_ratio)),
        Gc_min_ratio=float(fl.get("Gc_min_ratio", base.Gc_min_ratio)),
        ft_min_ratio=float(fl.get("ft_min_ratio", base.ft_min_ratio)),
        simp_exponent=exponents.pop() if exponents else base.simp_exponent)


def phase_field_length(cfg: dict) -> float:
    """The phase-field length of a configuration (cell widths). Raises if the file does not state it."""
    pf = cfg.get("phase_field") or {}
    value = pf.get("phase_field_length")
    if not isinstance(value, (int, float)):
        raise ValueError("the configuration does not state phase_field.phase_field_length as a number; the length is "
                         "a model parameter and is never derived from the mesh")
    return float(value)


def problem_from_config(cfg: dict, material_key: Optional[str] = None, **overrides) -> crax.Problem:
    """``crax.Problem`` with the material, floors, phase-field length, residual stiffness and filter of an
    evaluation configuration. ``material_key`` selects a regime of a file with several materials
    (``production`` / ``printed_regime`` in ``compact_tension.json``)."""
    material = cfg.get("material") or {}
    if material_key is not None:
        material = material[material_key]
    floors = dict(cfg.get("floors") or {})
    pf = cfg.get("phase_field") or {}
    processing = cfg.get("design_processing") or {}
    kwargs = dict(
        material=material_from_config(material, floors),
        phase_field_length=phase_field_length(cfg),
        residual_stiffness=float(floors.get("residual_stiffness", pf.get("residual_stiffness", 1e-9))),
        filter_radius=float(processing.get("filter_radius_elements", 2.5)),
        projection_threshold=float(processing.get("projection_eta", 0.5)),
    )
    kwargs.update(overrides)
    return crax.Problem(**kwargs)


def disorder_from_config(cfg: dict) -> crax.Disorder:
    d = cfg.get("disorder") or {}
    base = crax.Disorder()
    return crax.Disorder(
        correlation_length=float(d.get("correlation_length", base.correlation_length)),
        strength_cov=float(d.get("strength_cov", base.strength_cov)),
        toughness_cov=float(d.get("toughness_cov", base.toughness_cov)),
        cross_correlation=float(d.get("cross_correlation", base.cross_correlation)),
        energy_fraction=float(d.get("kl_energy", base.energy_fraction)),
        max_modes=int(d.get("kl_max_modes", base.max_modes)),
        periodic=str(d.get("model", "kl_lognormal_periodic")) == "kl_lognormal_periodic"
        if "model" in d else bool(d.get("periodic", True)))


def protocol_from_config(cfg: dict, **overrides) -> crax.CertificationProtocol:
    """``crax.CertificationProtocol`` of ``configs/evaluation/certification.json`` or ``rose.json``."""
    if "crax" in cfg:
        return crax.from_dict(crax.CertificationProtocol, cfg["crax"])
    loading = cfg["loading"]
    direction = tuple(loading.get("voigt", (1.0, 0.0, 0.0)))
    processing = cfg.get("design_processing") or {}
    realizations = cfg["realizations"]
    disorder = cfg.get("disorder") or {}
    kwargs = dict(
        problem=problem_from_config(cfg),
        loading=crax.Loading(amplitude=float(loading["max_strain"]), steps=int(loading["steps"]),
                             sweeps=int(loading["sweeps"]), direction=direction),
        disorder=disorder_from_config(cfg),
        refinement=int(cfg.get("block_replication_factor", 2)),
        beta=float(processing.get("projection_beta", 1024.0)),
        seeds=tuple(int(s) for s in realizations["seeds"]),
        samples=int(realizations["samples_per_seed"]),
        reference_grid=int(disorder.get("reference_grid") or 400),
    )
    kwargs.update(overrides)
    return crax.CertificationProtocol(**kwargs)


def quick_protocol(protocol: crax.CertificationProtocol, steps: int = 8, sweeps: int = 1) -> crax.CertificationProtocol:
    """The smoke-test version of a protocol: native grid (no block replication), few load steps, one realization."""
    return dataclasses.replace(protocol, refinement=1, seeds=protocol.seeds[:1], samples=1,
                               loading=dataclasses.replace(protocol.loading, steps=steps, sweeps=sweeps))


def quick_design(design: crax.Design, factor: int = 2) -> crax.Design:
    """A design subsampled by ``factor`` on each axis (quick mode only)."""
    meta = dict(design.metadata)
    return crax.Design(np.ascontiguousarray(design.x[::factor, ::factor]), design.beta, design.name, meta)


def load_designs(keys: Iterable[str], quick: bool = False, factor: int = 2) -> dict:
    out = {}
    for key in keys:
        d = crax.load_design(DESIGNS / key)
        d.name = key
        out[key] = quick_design(d, factor) if quick else d
    return out


def binary_cell(key: str) -> np.ndarray:
    """The evaluated binary cell of a design (support-rule binaries; CRAX-MWΩ at the 0.5 level set of its
    unbinarized physical density, as printed and as used in the finite specimens)."""
    folder = DESIGNS / key
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    rule = (meta.get("binarization") or {}).get("rule", "support")
    if rule == "half_density":
        return (np.load(folder / "unbinarized_physical_density.npy") > 0.5).astype(np.float64)
    return np.load(folder / "design.npy").astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------
# optimization recipes
# ---------------------------------------------------------------------------------------------------------------
def recipe_from_config(path) -> crax.Recipe:
    """``crax.Recipe`` of a run recipe in ``configs/optimization/`` (the exact recipe stored under ``"crax"``;
    ``crax.load_recipe``). A relative warm-start path (``initial_design``) is resolved against the repository."""
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "crax" not in cfg:
        raise ValueError(f"{path} carries no exact recipe block 'crax' (crax.to_dict(recipe))")
    recipe = crax.load_recipe(path)
    if recipe.initial_design and not Path(recipe.initial_design).is_absolute():
        recipe = dataclasses.replace(recipe, initial_design=str(REPO / recipe.initial_design))
    return recipe
