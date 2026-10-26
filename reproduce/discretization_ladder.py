#!/usr/bin/env python3
"""Discretization bias of the evaluation protocol: load steps x staggered sweeps (SI Fig. S2, SI Section S5).

Produces the rows behind SI Fig. S2: (a, b) the protocol factorial, the mean absorbed work of the unbinarized
CRAX-WU-LV and SIMP-KU-LV designs under 11 load programs (steps x sweeps from 20 x 2 to 272 x 6) on 8 paired
realizations, for the error relative to 272 x 6 and the ratio of the two designs' works; (c) the paired work advantage
of CRAX-WU-LV over SIMP-KU-LV on 48 realizations under 9 load programs (``--panel advantage``).
``analyze_discretization_ladder.py`` turns the rows into the panels' numbers (SI Section S5: work overstated by 127 %
and 61 % at 20 x 2, design ratio 0.88 against 1.24; 136 x 6 within 1.9-2.4 % of 272 x 6).

Protocol (``configs/evaluation/protocol_ladder.json``): resolution 100 (l = 0.025 = 2.5 elements), uniaxial strain
along x to 2 %, the floors of the optimization; the unbinarized designs ``designs/crax_wu_lv/unbinarized_variables.npy``
(at beta 129.7) and ``designs/simp_ku_lv/unbinarized_variables.npy`` (at beta 64; ``unbinarized_evaluation_beta``).
Factorial: physical density at that beta, solved without filter on the certification realizations (seed 424242,
samples 0-7, defined on the 400 x 400 reference grid; ``crax.certify`` without block replication). Advantage: the
design variables filtered and projected inside the solve (``crax.simulate``), on fresh periodic realizations of the
100 x 100 cell, seeds 424242-424244 x 16 samples (the paired validation of the original runs).

Inputs: the two designs, the protocol file. Outputs (``reproduce/results/discretization_ladder/``):
``factorial_rows.csv`` (schema of ``data/protocol/factorial_rows.csv``) and ``advantage_rows.csv`` (per realization).
Resumable.

Cost: the factorial is 11 programs x 2 designs x 8 realizations = 176 simulations at resolution 100, whose cost scales
with steps x sweeps (20 x 2: about 10 s, 272 x 6: about 3 min on a V100), about 3 GPU-hours; the advantage panel is
9 programs x 2 designs x 48 = 864 simulations, about 12 GPU-hours. A few GB of GPU memory.

Quick mode: designs subsampled to 50 x 50, programs 4 x 1 and 8 x 1, one realization.

Examples::

    python reproduce/discretization_ladder.py                     # panels a, b
    python reproduce/discretization_ladder.py --panel advantage   # panel c
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

import common
import crax

DESIGNS = ("crax_wu_lv", "simp_ku_lv")
ADVANTAGE_PROGRAMS = ((20, 2), (34, 2), (68, 2), (136, 2), (68, 6), (136, 6), (68, 12), (136, 12), (68, 24))
FIELDS = ["design", "state", "steps", "sweeps", "res", "seed", "sample", "work", "peak_load", "final_max_damage",
          "damage_onset_displacement"]


def unbinarized(key: str) -> crax.Design:
    folder = common.DESIGNS / key
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    beta = meta.get("unbinarized_evaluation_beta") or meta["binarization"]["final_beta"]
    return crax.Design(np.load(folder / "unbinarized_variables.npy"), beta=float(beta), name=key, metadata=meta)


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--panel", choices=("factorial", "advantage"), default="factorial")
    ap.add_argument("--programs", nargs="+", default=None, help="load programs as STEPSxSWEEPS, e.g. 20x2 136x6")
    args = ap.parse_args()
    cfg = common.load_config("protocol_ladder")
    problem = common.problem_from_config(cfg)
    disorder = common.disorder_from_config(cfg)
    if args.programs:
        programs = [tuple(int(v) for v in p.lower().split("x")) for p in args.programs]
    else:
        programs = [tuple(p) for p in cfg["loading"]["grid"]] if args.panel == "factorial" else list(ADVANTAGE_PROGRAMS)
    designs = {k: unbinarized(k) for k in DESIGNS}
    if args.panel == "factorial":
        seeds, samples = [424242], list(range(int(cfg["realizations"]["factorial"]["count"])))
    else:
        seeds = [int(s) for s in cfg["realizations"]["paired_advantage"]["seeds"]]
        samples = list(range(int(cfg["realizations"]["paired_advantage"]["count"]) // len(seeds)))
    if args.quick:
        programs = args.programs and programs or [(4, 1), (8, 1)]
        designs = {k: common.quick_design(d) for k, d in designs.items()}
        seeds, samples = seeds[:1], [0]
    out = args.out or common.output_dir("discretization_ladder", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    name = "factorial_rows.csv" if args.panel == "factorial" else "advantage_rows.csv"
    writer = common.RowWriter(out / name, FIELDS, ("design", "steps", "sweeps", "seed", "sample"))
    amplitude = float(cfg["loading"]["max_strain"])
    for steps, sweeps in programs:
        loading = crax.Loading(amplitude=amplitude, steps=steps, sweeps=sweeps)
        for key, design in designs.items():
            nely, nelx = design.shape
            prob = dataclasses.replace(problem, nelx=nelx, nely=nely)
            todo = [s for s in samples if not all(writer.has(design=key, steps=steps, sweeps=sweeps, seed=sd, sample=s)
                                                   for sd in seeds)]
            if not todo:
                continue
            rows = []
            if args.panel == "factorial":
                protocol = crax.CertificationProtocol(problem=prob, loading=loading, disorder=disorder, refinement=1,
                                                      beta=0.0, seeds=tuple(seeds), samples=len(samples))
                res = crax.certify({key: design}, protocol, samples=todo)
                rows = [(r["seed"], r["sample"], r["work"], r["peak_stress"], r["final_max_damage"],
                         r["damage_onset_strain"]) for r in res.rows]
            else:
                solver = crax.make_solver(prob, loading)
                for seed in seeds:
                    f = crax.realizations(prob, seed=seed, n_samples=len(samples), disorder=disorder)
                    for s in todo:
                        r = crax.simulate(design, prob, loading, solver=solver,
                                          realization=(f["strength_multiplier"][s], f["toughness_multiplier"][s]))
                        rows.append((seed, s, r.work, r.peak_stress, float(r.max_damage[-1]), r.damage_onset_strain))
            for seed, s, work, peak, dmax, onset in rows:
                if writer.has(design=key, steps=steps, sweeps=sweeps, seed=seed, sample=s):
                    continue
                writer.write({"design": key, "state": "unbinarized", "steps": steps, "sweeps": sweeps, "res": nelx,
                              "seed": seed, "sample": s, "work": work, "peak_load": peak, "final_max_damage": dmax,
                              "damage_onset_displacement": onset})
            common.log(f"{key} {steps} x {sweeps}: {len(rows)} realizations, mean work "
                       f"{np.mean([r[2] for r in rows]):.5e}")
    writer.close()
    common.log(f"wrote {out / name}")


if __name__ == "__main__":
    main()
