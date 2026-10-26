"""Access to the original solver for the regression tests (live comparison and reference generation)."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / "reference"


def original_code_path():
    path = os.environ.get("CRAX_ORIGINAL_CODE")
    return Path(path).expanduser().resolve() if path else None


def load_original():
    """Import the original solver and the evaluation scripts the regression cases call (None if unavailable)."""
    path = original_code_path()
    if path is None:
        return None, None
    sys.dont_write_bytecode = True  # never write caches into the original checkout
    for key in ("CRAX_E", "CRAX_GC", "CRAX_FT", "CRAX_NU", "CT_CRACK_ROWS", "CT_BEARING_DELTA", "CRACK_TOL_H"):
        os.environ.pop(key, None)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from core_cases import ORIGINAL_SOLVER_MODULE
    orig = importlib.import_module(ORIGINAL_SOLVER_MODULE)
    mods = {name: importlib.import_module(name) for name in (
        "benchmark_fixed_fields", "benchmark_rect_fields", "mesh_convergence_check", "evaluate_finite_specimens",
        "evaluate_supercell_scaling", "benchmark_geometry_eval", "ct_fast_solver")}
    mods["production_summary"] = json.dumps(PRODUCTION_RUN_SUMMARY)
    return orig, mods


# The run-summary keys the original evaluation scripts read to rebuild the production periodic-cell problem
# (values of the paper's optimization runs; certification overrides the load program and the grid).
PRODUCTION_RUN_SUMMARY = {
    "macro_strain": "uniaxial_x", "steps": 20, "stagger_iters": 2, "samples": 4, "volfrac": 0.35, "max_uy": 0.02,
    "move": 0.03, "penal_e": 3.0, "penal_gc": 3.0, "penal_strength": 3.0, "strength_min_ratio": 0.02,
    "e_min_ratio": 1e-09, "damage_kres": 1e-09, "phase_field_length": 0.025, "local_volume_radius": 6.0, "rmin": 2.5,
    "damage_gradient_mode": "straight-through", "damage_ste_tau": 0.001, "soft_history": True, "soft_drive": True,
    "soft_irreversibility": True, "soft_clip": True, "pfczm_softening": "linear", "pfczm_damage_newton_iters": 4,
    "damage_solve_mode": "projected", "damage_bound_tau": 0.5, "damage_bound_floor": 1e-05,
    "damage_bounded_newton_damping": 0.7, "damage_bounded_newton_max_step": 8.0, "linear_solve_ad_mode": "implicit",
    "u_preconditioner": "jacobi", "d_preconditioner": "jacobi", "mg_levels": 4, "mg_pre_sweeps": 2,
    "mg_post_sweeps": 2, "mg_omega": 0.6666666667, "mg_coarse_sweeps": 20, "grip_elements": 2, "recipe": "robust",
    "sample_model": "kl_lognormal_periodic", "kl_correlation_length": 0.15, "kl_energy": 0.99, "kl_max_modes": 256,
    "kl_strength_cov": 0.25, "kl_toughness_cov": 0.25, "kl_cross_correlation": 0.75, "kl_clip_min": 0.0,
    "kl_clip_max": 0.0, "seed": 7, "correlation_radius": 1.5,
}
