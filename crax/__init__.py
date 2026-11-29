"""CRAX: forward fracture simulation and fracture topology optimization of periodic cells.

Phase-field cohesive fracture (PF-CZM) on periodic unit cells and finite specimens, correlated lognormal disorder
of strength and fracture energy, differentiable staggered solves (straight-through or exact adjoint), and CVaR
topology optimization with MMA. Typical use::

    import crax

    design = crax.load_design("crax_wu")                    # designs/crax_wu (design.npy + metadata.json)
    rows = crax.certify(design, samples=[0])                 # sample 0 of the 3 certification seeds
    print(rows.rows[0]["work"], rows.rows[0]["peak_stress"])

    result = crax.optimize(crax.Recipe(load_mode="random_angle"), output_dir="runs/womega")

See ``docs/api.md`` for the interface. Importing ``crax`` enables 64-bit floats in JAX (all physics is double
precision) and, unless the variable is already set, stops JAX from preallocating most of the GPU memory.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from typing import Callable, Optional  # noqa: E402

from .config import (CERTIFICATION_LOADING, CERTIFICATION_PROTOCOL, OPTIMIZATION_LOADING,  # noqa: E402
                     ROSE_ANGLES, ROSE_PROTOCOL, CertificationProtocol, Disorder, Loading, Material, Problem, Recipe,
                     from_dict, load_direction, load_json, load_protocol, load_recipe, save_json, to_dict)
from .designs import Design, as_design, load_design, save_design  # noqa: E402
from .disorder import certification_fields  # noqa: E402
from .evaluation import (CertificationResult, SimulationResult, certify, directional_modulus,  # noqa: E402
                         homogenized_stiffness, physical_density, simulate, simulate_density, stiffness)
from .filters import binarize_support, upsample_block  # noqa: E402
from .optimizer import OptimizationResult, run_optimization  # noqa: E402
from .specimens import SPECIMENS, Specimen, design_masks, make_solver, make_specimen  # noqa: E402
from .statistics import (direction_dependence, holm, paired_comparison, spearman_exact,  # noqa: E402
                         unpaired_comparison)

__version__ = "1.0.3"

__all__ = [
    "CERTIFICATION_LOADING", "CERTIFICATION_PROTOCOL", "OPTIMIZATION_LOADING", "ROSE_ANGLES", "ROSE_PROTOCOL",
    "SPECIMENS", "CertificationProtocol", "CertificationResult", "Design", "Disorder", "Loading", "Material",
    "OptimizationResult", "Problem", "Recipe", "SimulationResult", "Specimen", "as_design", "binarize_support",
    "certification_fields", "certify", "design_masks", "direction_dependence", "directional_modulus", "from_dict",
    "holm", "homogenized_stiffness", "load_design", "load_direction", "load_json", "load_protocol", "load_recipe",
    "make_solver", "make_specimen", "optimize", "paired_comparison",
    "physical_density", "realizations", "save_design", "save_json", "simulate", "simulate_density",
    "spearman_exact", "stiffness",
    "to_dict", "unpaired_comparison", "upsample_block", "__version__",
]


def optimize(recipe: Optional[Recipe] = None, output_dir=None, progress: Optional[Callable[[dict], None]] = None,
             max_iterations: Optional[int] = None, resume: bool = True) -> OptimizationResult:
    """Run fracture topology optimization of one design (defaults: the paper's CRAX-WU recipe).

    ``output_dir`` enables per-iteration checkpoints and resumption; ``progress(row)`` receives each iteration's
    history row; ``max_iterations`` overrides ``recipe.max_iterations``. Finite specimens (``recipe.problem.specimen``)
    keep their pads, grips and notches fixed. Returns an :class:`OptimizationResult`; ``result.design()`` gives the
    final :class:`Design`.
    """
    recipe = Recipe() if recipe is None else recipe
    solver = make_solver(recipe.problem, recipe.loading)
    solid_mask, void_mask = design_masks(solver, recipe.problem.specimen, recipe.problem.grip_elements)
    return run_optimization(solver, recipe, solid_mask, void_mask, output_dir=output_dir, progress=progress,
                            max_iterations=max_iterations, resume=resume)


def realizations(problem: Optional[Problem] = None, seed: int = 424242, n_samples: int = 4,
                 disorder: Optional[Disorder] = None) -> dict:
    """``n_samples`` fresh realizations of seed ``seed`` on the grid of ``problem`` (as drawn during optimization,
    on supercells and on finite specimens). Returns grids ``(n, nely, nelx)`` and element-order multipliers."""
    from . import disorder as disorder_mod
    problem = Problem() if problem is None else problem
    disorder = Disorder() if disorder is None else disorder
    nely, nelx = problem.shape
    if disorder.periodic:
        return disorder_mod.sample_periodic(nelx, nely, problem.element_size, int(n_samples),
                                            jax.random.PRNGKey(int(seed)), disorder)
    solver = make_solver(problem, Loading(steps=1, sweeps=1))
    return disorder_mod.sample(solver, int(n_samples), jax.random.PRNGKey(int(seed)), disorder)
