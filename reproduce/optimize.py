#!/usr/bin/env python3
"""Optimize a paper design from its run recipe in ``configs/optimization/``.

Produces: the designs of main-text Fig. 2c and SI Table S2 (optimization runs): CRAX-WΩ (``crax_womega``), CRAX-WU
(``crax_wu``), CRAX-WU-LV (``crax_wu_lv``), CRAX-MWΩ (``crax_mwomega``), SIMP-KU (``simp_ku``), SIMP-KU-LV
(``simp_ku_lv``), SIMP-KΩ (``simp_komega``); also every SI variant with a recipe (seed runs, uniform start, exact
adjoint, certification-discretization runs, warm starts) and the standard-problem twins
(``standard_problems/<problem>/<variant>``, Fig. 2a,b).

Inputs: ``configs/optimization/<design>.json``: the exact ``crax.Recipe`` under ``"crax"`` (``crax.load_recipe``;
material, phase-field length 0.025 L, load program, disorder, objective and risk measure, constraints, continuation,
MMA settings, start), next to a descriptive version of the same settings.

Outputs (``reproduce/results/optimization/<design>/``): ``recipe.json`` (the exact ``crax.Recipe``),
``checkpoint.npz`` and ``history.json`` (written every iteration; an interrupted run resumes), ``design/``
(final design variables at the final beta, ``crax.save_design`` layout) and ``summary.json`` (iterations,
termination, final beta and grey fraction next to the ``outcome`` block of the recipe file). The certified paper
designs in ``designs/`` are the support-rule binaries of such runs (``crax.binarize_support``).

Cost (SI Table S26 and the run logs): a CRAX cell (1000 iterations, batch 4, 20 x 2) takes 30-35 h on one A100 and
requests about 38 GB of GPU memory in one allocation (reverse pass about 18 GB per staggered sweep at batch 4); it
does not fit a 20 GB GPU unless the batch is reduced (``--batch-size``, which changes the recipe). CRAX-MWΩ and the
certification-discretization runs (40 x 12 and 136 x 6 with rematerialized load steps) took about 10-13 min per
iteration on A100/H200 GPUs. SIMP designs take minutes on any GPU. A standard-problem twin takes 1.4-1.7 h on an L40S.
Independent runs reproduce the recipe, not the identical cell (GPU reductions are not bitwise deterministic; SI S11).

Quick mode: 24 x 24 grid (finite specimens: a quarter of the grid), 4 load steps x 1 sweep, batch 2, 3 iterations.

Examples::

    python reproduce/optimize.py --design crax_womega
    python reproduce/optimize.py --design simp_komega
    python reproduce/optimize.py --design standard_problems/vnotch_bending/warm_peak
    python reproduce/optimize.py --design crax_wu --quick
"""

from __future__ import annotations

import dataclasses
import json
import time


import common
import crax

def build_recipe(key: str) -> crax.Recipe:
    return common.recipe_from_config(common.CONFIGS / "optimization" / f"{key}.json")


def quick_recipe(recipe: crax.Recipe) -> crax.Recipe:
    p = recipe.problem
    if p.specimen == "periodic_cell":
        problem = dataclasses.replace(p, nelx=24, nely=24)
    else:
        problem = dataclasses.replace(p, nelx=max(8, p.nelx // 4), nely=max(8, p.shape[0] // 4))
    batch = 1 if recipe.objective == "stiffness" else 2
    return dataclasses.replace(
        recipe, problem=problem, loading=dataclasses.replace(recipe.loading, steps=4, sweeps=1),
        batch_size=batch, monitor_samples=1, validation_every=1, max_iterations=3, initial_design=None,
        convergence_min_iterations=1)


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--design", required=True, help="key of configs/optimization/ (e.g. crax_womega)")
    ap.add_argument("--max-iterations", type=int, default=None, help="stop after this many iterations")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="override the batch size (changes the recipe; for GPUs with less than ~40 GB)")
    args = ap.parse_args()

    recipe = build_recipe(args.design)
    if args.batch_size is not None:
        recipe = dataclasses.replace(recipe, batch_size=int(args.batch_size))
        common.log(f"batch size overridden to {args.batch_size}: this is no longer the paper recipe")
    if args.quick:
        recipe = quick_recipe(recipe)
    out = args.out or common.output_dir("optimization", args.quick) / args.design.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    crax.save_json(recipe, out / "recipe.json")
    common.log(f"{args.design}: {recipe.problem.specimen} {recipe.problem.nelx} x {recipe.problem.shape[0]}, "
               f"objective {recipe.objective}, load mode {recipe.load_mode}, l = {recipe.problem.phase_field_length} L, "
               f"{recipe.loading.steps} x {recipe.loading.sweeps} to {recipe.loading.amplitude}, "
               f"max {recipe.max_iterations} iterations; devices {common.device_summary()}")

    t0 = time.time()

    def progress(row):
        if row["iteration"] % (1 if args.quick else 10) == 0:
            common.log(f"it {row['iteration']:5d} beta {row['beta']:8.2f} "
                       f"objective {(row.get('batch_mean_objective') or float('nan')):.5e} "
                       f"volume {row.get('volume', float('nan')):.4f} grey {row.get('gray_fraction', float('nan')):.4f}")

    result = crax.optimize(recipe, output_dir=out, progress=progress, max_iterations=args.max_iterations)
    design = result.design(args.design.replace("/", "__"))
    crax.save_design(design, out / "design", source=f"configs/optimization/{args.design}.json")
    cfg = json.loads((common.CONFIGS / "optimization" / f"{args.design}.json").read_text(encoding="utf-8"))
    last = result.history[-1] if result.history else {}
    summary = {"design": args.design, "quick": args.quick, "iterations": result.iterations,
               "termination": result.termination, "optimized_beta": result.optimized_beta,
               "final_gray_fraction": last.get("gray_fraction"), "final_volume": last.get("volume"),
               "wall_seconds": time.time() - t0, "devices": common.device_summary(),
               "recorded_outcome": cfg.get("outcome")}
    common.write_json(out / "summary.json", summary)
    common.log(f"done: {result.iterations} iterations ({result.termination}), beta {result.optimized_beta:.2f}; "
               f"recorded run: {cfg.get('outcome')}; wrote {out}")


if __name__ == "__main__":
    main()
