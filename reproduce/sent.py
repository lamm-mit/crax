#!/usr/bin/env python3
"""Virtual single-edge-notched tension (SENT) specimens: apparent toughness K_Q of each design at 12 lattice angles.

Produces: the rows behind main-text Fig. 3a (K_Q roses and their D), Fig. 5e,f (toughness swing and damage spread
of the cracked specimens) and SI Table S17 (apparent toughness of virtual SENT specimens); ``analyze_sent.py`` makes
the table.

Protocol (``configs/evaluation/sent.json``; ``crax.make_specimen("sent", ...)``): the binary cell (beta 1024,
filter r_min 2.5) tiled 8 x 9 cells (width W = 8, height 9; the regular hexagon 8 x 5 of its rectangular cells, height
8.65) at h = 0.01 cell and l = 0.025 cell, the lattice rotated inside the fixed specimen by the label L = 0, 15, ...,
165 degrees (load direction phi = (L + 90) mod 180 from the cell x axis), solid grip strips 50 elements (half a cell)
deep, an edge crack of one node row held at d = 1 from the left edge at mid-height to a = 0.45 W; top edge displaced
by u_y to 0.09 cell (hexagon 0.087, the same nominal strain) in 68 load steps x 6 sweeps, bottom edge on rollers with
the centre node pinned; four realizations (seed 424242, samples 0-3) of the periodic K-L basis on the specimen grid
with 256 modes per unit area, the same at every angle (and for every square-cell design).
K_Q = Y (P / W) sqrt(pi a), Y = 0.991, P = peak of the top-edge reaction; specific K_Q = K_Q / binary solid fraction.

Inputs: ``designs/<key>/`` (support-rule binaries; CRAX-MWΩ at the 0.5 level set of its physical density), the
protocol file. Outputs (``reproduce/results/sent/``): ``sent_rows.csv`` (schema of
``data/cracked_specimens/sent_rows.csv`` plus ``K_Q``), ``curves/<design>__L<LLL>__<seed>__<sample>.npy``
(displacement, |reaction|), ``fields/<...>_final.npz`` (final damage on the node grid, for the damage-spread analysis
of Fig. 5e). Resumable.

Cost: about 50 min per specimen on a V100 (720 000 elements); 48 specimens per design, about 40 GPU-hours per design,
about 360 GPU-hours for the nine designs of Table S17. Peak GPU memory about 10 GB (forward only).

Quick mode: cell subsampled to 50 x 50, 2 x 2 cells, grips of 12 elements, 6 x 1 load steps, one realization, label 90,
one design.

Examples::

    python reproduce/sent.py --designs crax_womega --labels 0 90
    python reproduce/sent.py                         # all nine designs x 12 labels (Table S17)
"""

from __future__ import annotations

import math

import numpy as np

import common
import crax

SENT_DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "squashed_honeycomb", "regular_hexagon", "running_bond",
                "voronoi_foam", "simp_komega", "simp_ku", "crax_mwomega")
Y_SENT = 0.991
FIELDS = ["design", "angle_label_deg", "phi_deg", "test", "tiling", "cells", "cell_angle", "seed", "sample", "work",
          "peak_load", "final_mean_damage", "final_max_damage", "K_Q", "width", "height", "a_over_W"]


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None)
    ap.add_argument("--labels", nargs="+", type=float, default=None, help="lattice rotation labels L (degrees)")
    ap.add_argument("--samples", type=int, default=None, help="realizations per specimen (default 4)")
    args = ap.parse_args()

    cfg = common.load_config("sent")
    spec, load, real = cfg["specimen"], cfg["loading"], cfg["realizations"]
    problem = common.problem_from_config(cfg)
    labels = args.labels or cfg["lattice_angles_deg"]
    keys = args.designs or list(SENT_DESIGNS)
    n_samples = args.samples or int(real["samples_per_seed"])
    seed = int(real["seeds"][0])
    steps, sweeps = int(load["steps"]), int(load["sweeps"])
    grip = int(round(spec["grip_strip_depth"] / spec["element_size"]))
    factor = 1
    if args.quick:
        labels = args.labels or [90]
        keys = keys[:1] if args.designs is None else keys
        n_samples, steps, sweeps, factor = 1, 6, 1, 2
        grip = 12
    out = args.out or common.output_dir("sent", args.quick)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    (out / "fields").mkdir(parents=True, exist_ok=True)
    common.write_json(out / "protocol.json", {"config": "configs/evaluation/sent.json", "problem": crax.to_dict(problem),
                                              "labels": labels, "designs": keys, "samples": n_samples,
                                              "steps": steps, "sweeps": sweeps, "grip_elements": grip,
                                              "quick": args.quick, "devices": common.device_summary()})
    writer = common.RowWriter(out / "sent_rows.csv", FIELDS, ("design", "angle_label_deg", "seed", "sample"))
    for key in keys:
        cell = common.binary_cell(key)[::factor, ::factor]
        divisor = crax.load_design(common.DESIGNS / key).specific_divisor
        hexagon = cell.shape[0] != cell.shape[1]
        tiling = tuple(spec["regular_hexagon"]["tiling"]) if hexagon else tuple(spec["tiling"])
        # the 8 x 5 hexagon block is 8.65 high: top displacement 0.087 (the same nominal strain), sent.json
        amplitude = float(spec["regular_hexagon"]["max_displacement"] if hexagon else load["max_displacement"])
        if args.quick:
            tiling = (2, 1) if hexagon else (2, 2)
        for L in labels:
            L_label = int(L) if float(L).is_integer() else float(L)
            if all(writer.has(design=key, angle_label_deg=L_label, seed=seed, sample=i) for i in range(n_samples)):
                continue
            specimen = crax.make_specimen(
                "sent", cell, beta=float(cfg["design_processing"]["projection_beta"]), problem=problem,
                loading=crax.Loading(amplitude=amplitude, steps=steps, sweeps=sweeps), tiling=tiling, angle=float(L),
                crack_fraction=float(spec["a_over_W"]), grip_elements=grip,
                disorder=common.disorder_from_config(cfg))
            W, H = specimen.info["width"], specimen.info["height"]
            a = float(spec["a_over_W"]) * W
            fields = specimen.realizations(seed, n_samples)
            for i in range(n_samples):
                if writer.has(design=key, angle_label_deg=L_label, seed=seed, sample=i):
                    continue
                r = specimen.simulate(fields["strength_multiplier"][i], fields["toughness_multiplier"][i])
                u = np.asarray(r["displacements"])
                R = np.abs(np.asarray(r["reactions"]))
                P = float(r["peak_reaction"])
                kq = Y_SENT * (P / W) * math.sqrt(math.pi * a)
                stem = f"{key}__L{int(round(float(L))):03d}__{seed}__{i}"
                np.save(out / "curves" / f"{stem}.npy", np.stack([u, R]))
                np.savez_compressed(out / "fields" / f"{stem}_final.npz",
                                    final_damage=np.asarray(r["final_damage"], dtype=np.float32),
                                    rho=np.asarray(r["rho"], dtype=np.float16),
                                    nelx=specimen.solver.nelx, nely=specimen.solver.nely)
                writer.write({"design": key, "angle_label_deg": L_label, "phi_deg": int(round(float(L) + 90)) % 180,
                              "test": "sent", "tiling": f"{tiling[0]}x{tiling[1]}", "cells": tiling[0] * tiling[1],
                              "cell_angle": float(L), "seed": seed, "sample": i,
                              "work": float(r["absorbed_work"]), "peak_load": P,
                              "final_mean_damage": float(np.asarray(r["mean_damage"])[-1]),
                              "final_max_damage": float(np.asarray(r["max_damage"])[-1]), "K_Q": kq,
                              "width": W, "height": H, "a_over_W": float(spec["a_over_W"])})
                common.log(f"{key} L {L_label} sample {i}: peak {P:.5e} K_Q {kq:.5f} specific {kq / divisor:.5f}")
    writer.close()
    common.log(f"wrote {out / 'sent_rows.csv'}")


if __name__ == "__main__":
    main()
