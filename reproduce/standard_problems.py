#!/usr/bin/env python3
"""Standard fracture problems: evaluation of the fracture-optimized twins and their stiffness twins.

Produces: the rows behind main-text Fig. 2a,b and SI Table S9 (all fracture-optimized twins: work and peak-load
ratios against the stiffness twin of the same problem, on the deterministic field and over four realizations);
``analyze_standard_problems.py`` makes the table. The twins themselves are optimized by ``optimize.py --design
standard_problems/<problem>/<variant>`` from ``configs/optimization/standard_problems/``.

Protocol (``configs/evaluation/standard_problems.json``): the physical density of each twin at its final projection
(beta 64; ``designs/standard_problems/<problem>/<variant>/physical_density.npy``) is block-replicated x2 (64 x 32 ->
128 x 64, 48 x 48 -> 96 x 96) and solved without filter (``crax.simulate_density``) under the problem's boundary
conditions (``crax.specimens``), with the material, floors (strength floor 0.15) and phase-field length of the
problem's recipe (0.0390625 or 0.0520833 domain widths: five elements of the evaluation mesh, the same for both twins),
136 load steps x 6 sweeps to the displacement window of the evaluation run (0.006; SENT-shear run 0.02, L-bracket runs
0.03; ``evaluation_runs`` of the protocol file), on the deterministic field (all multipliers 1) and four
realizations (seed 424242) of the open-domain K-L lognormal model on the evaluation mesh.

Inputs: ``designs/standard_problems/``, ``configs/optimization/standard_problems/`` (physics of each problem),
``configs/evaluation/standard_problems.json`` (``evaluation_runs``: which designs each run evaluated, and its
window). Outputs
(``reproduce/results/standard_problems/``): ``twin_rows.csv`` (schema of ``data/standard_problems/twin_rows.csv``),
``curves/``. Resumable.

Cost (SI Table S26): 0.1-0.15 h per twin (5 simulations) on an L40S; the 13 evaluation runs (50 designs) about
6 GPU-hours. A deterministic simulation takes about 2 min on a CPU.

Quick mode: native mesh (no replication), 8 x 1 load steps, deterministic field and one realization, the V-notch
run only.

Examples::

    python reproduce/standard_problems.py --runs vnotch_bending
    python reproduce/standard_problems.py                 # all 13 evaluation runs
"""

from __future__ import annotations

import dataclasses

import numpy as np

import common
import crax

FIELDS = ["evaluation_run", "problem", "variant", "objective", "sample", "work", "peak_load", "u_at_peak",
          "final_max_damage", "damage_onset_displacement"]


def evaluation_runs(cfg: dict) -> dict:
    """{run: (window, [(problem, variant), ...])} from ``evaluation_runs`` of the protocol file."""
    return {run: (float(rec["max_displacement"]), [tuple(k.split("/")) for k in rec["designs"]])
            for run, rec in cfg["evaluation_runs"].items()}


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--runs", nargs="+", default=None,
                    help="evaluation runs (keys of evaluation_runs in configs/evaluation/standard_problems.json)")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    cfg = common.load_config("standard_problems")
    steps, sweeps = int(cfg["loading"]["steps"]), int(cfg["loading"]["sweeps"])
    factor = int(cfg["design_processing"]["refinement_factor"])
    seed = int(cfg["realizations"]["disorder_seed"])
    n_samples = args.samples
    runs = evaluation_runs(cfg)
    selected = args.runs or list(runs)
    if args.quick:
        selected = args.runs or ["vnotch_bending"]
        steps, sweeps, factor, n_samples = 8, 1, 1, 1
    out = args.out or common.output_dir("standard_problems", args.quick)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    writer = common.RowWriter(out / "twin_rows.csv", FIELDS, ("evaluation_run", "problem", "variant", "sample"))
    for run in selected:
        window, designs = runs[run]
        if args.quick:
            designs = designs[:2]
        for problem_key, variant in designs:
            folder = common.DESIGNS / "standard_problems" / problem_key / variant
            recipe = common.recipe_from_config(common.CONFIGS / "optimization" / "standard_problems" / problem_key /
                                               f"{variant}.json")
            objective = recipe.objective
            rho = np.load(folder / "physical_density.npy")
            if factor > 1:
                rho = crax.upsample_block(rho, factor)
            nely, nelx = rho.shape
            prob = dataclasses.replace(recipe.problem, nelx=nelx, nely=nely)
            loading = crax.Loading(amplitude=window, steps=steps, sweeps=sweeps)
            solver = crax.make_solver(prob, loading)
            fields = crax.realizations(prob, seed=seed, n_samples=n_samples, disorder=recipe.disorder)
            for sample in ["det"] + list(range(n_samples)):
                if writer.has(evaluation_run=run, problem=problem_key, variant=variant, sample=sample):
                    continue
                real = None if sample == "det" else (fields["strength_multiplier"][sample],
                                                     fields["toughness_multiplier"][sample])
                r = crax.simulate_density(rho, prob, loading, realization=real, solver=solver)
                R = np.abs(r.reaction)
                np.save(out / "curves" / f"{run}__{problem_key}__{variant}__{sample}.npy", np.stack([r.strain, R]))
                writer.write({"evaluation_run": run, "problem": problem_key, "variant": variant,
                              "objective": objective, "sample": sample, "work": r.work, "peak_load": r.peak_stress,
                              "u_at_peak": r.strain_at_peak, "final_max_damage": float(r.max_damage[-1]),
                              "damage_onset_displacement": r.damage_onset_strain})
                common.log(f"{run} {problem_key}/{variant} {sample}: work {r.work:.5e} peak {r.peak_stress:.5e}")
    writer.close()
    common.log(f"wrote {out / 'twin_rows.csv'}")


if __name__ == "__main__":
    main()
