#!/usr/bin/env python3
"""Periodic supercells: the scale ladder 1 x 1 to 16 x 16 and the 12-direction supercell roses.

Produces: the rows behind main-text Fig. 5d and SI Fig. S11a,b (4 x 4 damage fields, single-cell curves), SI Fig. S6
(the scale ladder: specific work and peak stress per cell against supercell size) and, with ``--angles``, SI Fig. S8b
(worst-direction against angle-mean work of 4 x 4 and 8 x 8 supercells). ``analyze_supercells.py`` makes the tables.

Protocol (``configs/evaluation/supercell.json``; ``crax.make_specimen("supercell", ...)``): the design variables tiled
n x n (which commutes with the periodic filter and the projection at beta 1024), element size 0.01 cell and l = 0.025
cell fixed, macroscopic uniaxial strain to 2 % in 68 load steps x 6 sweeps (along x, or at the angles of the rose,
rounded to 6 decimals as in the single-cell roses), four realizations (seed 424242) drawn fresh on each supercell
torus with max(256, 256 n^2) K-L modes, so all square cells of a size see identical fields (the 100 x 173 regular
hexagon has its own). The reaction is per supercell (|Omega| sigma_bar); per-cell values divide by n^2 (hexagon:
also by its cell area 1.73 for values per unit area of the square cell). ``post_damage_work`` is the work absorbed
after the material-weighted mean damage has grown by 2 % (``crax.objectives.response_metrics``).

Inputs: ``designs/<key>/``, the protocol file. Outputs (``reproduce/results/supercells/``): ``supercell_rows.csv``
(schema of ``data/scale_transfer/supercell_rows.csv`` plus ``angle_deg`` and ``physical_fraction``), ``curves/``,
and with ``--fields`` the final damage of every simulation (``fields/``, Fig. 5d). Resumable.

Cost (development log, V100): 1 x 1 about 2 min, 4 x 4 about 30 min, 8 x 8 about 4.2 h and 16 x 16 about 16 h per
4-realization job (H200: 16 x 16 about 3 h); the ladder of 8 designs about 170 GPU-hours, dominated by 16 x 16; the
supercell roses (4 x 4 and 8 x 8, 12 angles, 6 designs) about 350 GPU-hours. Peak GPU memory: about 40 GB at 16 x 16
(2.6 million elements; run 16 x 16 on an 80 GB GPU), a few GB up to 4 x 4.

Quick mode: cells subsampled to 50 x 50, tilings 1 x 1 and 2 x 2, 6 x 1 load steps, one realization, one design.

Examples::

    python reproduce/supercells.py --tilings 1x1 2x2 4x4               # ladder rungs of all designs
    python reproduce/supercells.py --tilings 4x4 8x8 --angles 0 15 30 45 60 75 90 105 120 135 150 165
"""

from __future__ import annotations

import numpy as np

import common
import crax
from crax.objectives import response_metrics

LADDER_DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "simp_ku", "simp_komega", "running_bond",
                  "squashed_honeycomb", "regular_hexagon")
FIELDS = ["design", "evaluation_run", "tiling", "cells", "angle_deg", "seed", "sample", "work", "work_per_cell",
          "peak_load", "peak_load_per_cell", "post_damage_work_per_cell", "mean_damage", "physical_fraction",
          "cell_area"]


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None)
    ap.add_argument("--tilings", nargs="+", default=None, help="e.g. 1x1 2x2 4x4 8x8 16x16")
    ap.add_argument("--angles", nargs="+", type=float, default=None, help="load directions (default: x only)")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--fields", action="store_true", help="save the final damage field of every simulation")
    args = ap.parse_args()

    cfg = common.load_config("supercell")
    problem = common.problem_from_config(cfg)
    disorder = common.disorder_from_config(cfg)
    load = cfg["loading"]
    tilings = args.tilings or cfg["tilings"]
    angles = args.angles or [0.0]
    keys = args.designs or list(LADDER_DESIGNS)
    n_samples = args.samples or int(cfg["realizations"]["samples_per_seed"])
    seed = int(cfg["realizations"]["seeds"][0])
    steps, sweeps, factor = int(load["steps"]), int(load["sweeps"]), 1
    if args.quick:
        tilings = args.tilings or ["1x1", "2x2"]
        keys = keys[:1] if args.designs is None else keys
        n_samples, steps, sweeps, factor = 1, 6, 1, 2
    out = args.out or common.output_dir("supercells", args.quick)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    if args.fields:
        (out / "fields").mkdir(parents=True, exist_ok=True)
    common.write_json(out / "protocol.json", {"config": "configs/evaluation/supercell.json",
                                              "problem": crax.to_dict(problem), "disorder": crax.to_dict(disorder),
                                              "steps": steps, "sweeps": sweeps, "tilings": tilings, "angles": angles,
                                              "designs": keys, "quick": args.quick, "devices": common.device_summary()})
    writer = common.RowWriter(out / "supercell_rows.csv", FIELDS, ("design", "tiling", "angle_deg", "seed", "sample"))
    beta = float(cfg["design_processing"]["projection_beta"])
    for key in keys:
        design = common.load_designs([key], quick=args.quick, factor=factor)[key]
        for tiling in tilings:
            nx, ny = (int(v) for v in tiling.lower().split("x"))
            cells = nx * ny
            for angle in angles:
                angle_label = int(angle) if float(angle).is_integer() else float(angle)
                if all(writer.has(design=key, tiling=tiling, angle_deg=angle_label, seed=seed, sample=i)
                       for i in range(n_samples)):
                    continue
                direction = crax.load_direction(float(angle), decimals=6) if angle else (1.0, 0.0, 0.0)
                specimen = crax.make_specimen(
                    "supercell", design.x, beta=beta, problem=problem, tiling=(nx, ny), disorder=disorder,
                    loading=crax.Loading(amplitude=float(load["max_strain"]), steps=steps, sweeps=sweeps,
                                         direction=direction))
                area_cell = specimen.solver.width * specimen.solver.height / cells
                fields = specimen.realizations(seed, n_samples)
                for i in range(n_samples):
                    if writer.has(design=key, tiling=tiling, angle_deg=angle_label, seed=seed, sample=i):
                        continue
                    r = specimen.simulate(fields["strength_multiplier"][i], fields["toughness_multiplier"][i])
                    m = response_metrics(r)
                    u = np.asarray(r["displacements"])
                    R = np.abs(np.asarray(r["reactions"]))
                    stem = f"{key}__{tiling}__deg{int(round(float(angle))):03d}__{seed}__{i}"
                    np.save(out / "curves" / f"{stem}.npy", np.stack([u, R]))
                    if args.fields:
                        np.savez_compressed(out / "fields" / f"{stem}_final.npz",
                                            final_damage=np.asarray(r["final_damage"], dtype=np.float32),
                                            rho=np.asarray(r["rho"], dtype=np.float16),
                                            nelx=specimen.solver.nelx, nely=specimen.solver.nely, cells=cells)
                    work = float(r["absorbed_work"])
                    peak = float(r["peak_reaction"])
                    writer.write({"design": key, "evaluation_run": "reproduce", "tiling": tiling, "cells": cells,
                                  "angle_deg": angle_label, "seed": seed, "sample": i, "work": work,
                                  "work_per_cell": work / cells, "peak_load": peak, "peak_load_per_cell": peak / cells,
                                  "post_damage_work_per_cell": float(m["post_damage_work"]) / cells,
                                  "mean_damage": float(m["damage"]), "physical_fraction": float(np.mean(r["rho"])),
                                  "cell_area": area_cell})
                    common.log(f"{key} {tiling} {angle_label} deg sample {i}: work/cell {work / cells:.5e} "
                               f"peak/cell {peak / cells:.5e}")
    writer.close()
    common.log(f"wrote {out / 'supercell_rows.csv'}")


if __name__ == "__main__":
    main()
