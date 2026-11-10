#!/usr/bin/env python3
"""Uniaxial certification along x of the paper designs (per-realization rows).

Produces: the rows behind main-text Fig. 2d,e and SI Tables S5 (CRAX-WU-LV against every reference), S6 (CRAX-WU)
and, with ``--unbinarized``, S7 (the designs before binarization). ``analyze_certification.py`` turns the rows into
the tables (paired statistics, Holm).

Protocol (``configs/evaluation/certification.json``; ``crax.certify``): design variables filtered (r_min 2.5
elements) and projected at beta = 1024 on the native 100 x 100 grid, physical density block-replicated to 200 x 200,
phase-field length 0.025 L (5 elements), floors of the optimization, 136 load steps x 6 staggered sweeps to 2 %
uniaxial strain along x, 48 held-out realizations (seeds 424242-424244 x samples 0-15) defined on the 400 x 400
reference grid and spectrally truncated to the mesh (shared by every square cell; the 100 x 173 regular hexagon has its
own 400 x 692 reference grid). ``--unbinarized``: the same with each design's unbinarized variables projected at
``unbinarized_evaluation_beta`` of its metadata (``configs/evaluation/unbinarized_certification.json``).

Inputs: ``designs/<key>/`` and the protocol file. Outputs: ``reproduce/results/certification/rows.csv`` (or
``unbinarized_rows.csv``), one row per (design, seed, sample) in the schema of
``data/certification/certification_rows.csv`` (``work`` and ``peak_load`` per cell; divide by the cell area ``ny/nx``
for per-area values and by ``specific_divisor`` for specific values), and ``protocol.json``. Rows already present are
skipped, so an interrupted run resumes.

Cost: one realization takes about 5.5 min on a V100S (forward solve only, a few GB of GPU memory), so a design costs
about 4.4 GPU-hours and the nine designs of Tables S5-S6 about 40 GPU-hours; Table S7 (five designs) about 22.
Comparing a full-resolution realization with ``data/certification/certification_rows.csv``: GPU-to-GPU and CPU-to-GPU
differences of about 1e-3 relative in post-peak work are expected (non-associative reductions); the peak agrees to
about 1e-6.

Quick mode: designs subsampled to 50 x 50, no block replication, 8 load steps x 1 sweep, one realization, two designs.

Examples::

    python reproduce/certify.py                                   # Tables S5-S6, all nine designs
    python reproduce/certify.py --designs crax_wu running_bond --samples 0
    python reproduce/certify.py --unbinarized                     # Table S7
    python reproduce/certify.py --designs running_bond --angle 90 # running bond along its bricks (Fig. 2d,e)
    python reproduce/certify.py --designs running_bond --angle 90 --samples 0 1 2   # one shard of 3 samples
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

import common
import crax

UNBINARIZED_DESIGNS = ("crax_wu_lv", "simp_ku", "simp_komega", "running_bond", "squashed_honeycomb")
FIELDS = ["design", "protocol", "res", "seed", "sample", "work", "peak_load", "final_max_damage",
          "damage_onset_displacement", "nx", "ny", "cell_area", "specific_divisor", "physical_fraction"]


def unbinarized_design(key: str) -> crax.Design:
    folder = common.DESIGNS / key
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    beta = float(meta["unbinarized_evaluation_beta"])
    return crax.Design(np.load(folder / "unbinarized_variables.npy"), beta=beta, name=key, metadata=meta)


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None, help="design keys (default: the designs of the table)")
    ap.add_argument("--samples", nargs="+", type=int, default=None, help="subset of sample indices (default all 16)")
    ap.add_argument("--unbinarized", action="store_true", help="SI Table S7: unbinarized designs at their final beta")
    ap.add_argument("--angle", type=float, default=0.0,
                    help="load direction phi in degrees from the cell x axis (default 0); rows of phi != 0 are written "
                         "under <design>_phi<angle>, e.g. running_bond_phi90 (Fig. 2d,e, Tables S5-S6)")
    args = ap.parse_args()

    cfg = common.load_config("certification")
    protocol = common.protocol_from_config(cfg)
    if args.unbinarized:
        protocol = dataclasses.replace(protocol, beta=0.0)       # 0: each design's own beta (crax.certify)
        keys = args.designs or list(UNBINARIZED_DESIGNS)
        designs = {k: unbinarized_design(k) for k in keys}
        if args.quick:
            designs = {k: common.quick_design(d) for k, d in designs.items()}
    else:
        keys = args.designs or list(common.CERTIFICATION_ANCHORS + common.CERTIFICATION_REFERENCES)
        designs = common.load_designs(keys, quick=args.quick)
    if args.quick:
        protocol = common.quick_protocol(protocol)
        if args.designs is None:
            designs = dict(list(designs.items())[:2])
    out = args.out or common.output_dir("certification", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    name = "unbinarized_rows.csv" if args.unbinarized else "rows.csv"
    common.write_json(out / ("unbinarized_protocol.json" if args.unbinarized else "protocol.json"),
                      {"protocol": crax.to_dict(protocol), "designs": list(designs), "quick": args.quick,
                       "devices": common.device_summary()})
    common.log(f"certification of {list(designs)}: l = {protocol.problem.phase_field_length} L, refinement "
               f"{protocol.refinement}, {protocol.loading.steps} x {protocol.loading.sweeps}, seeds {protocol.seeds} x "
               f"{protocol.samples}; devices {common.device_summary()}")

    writer = common.RowWriter(out / name, FIELDS, ("design", "seed", "sample"))
    samples = args.samples if args.samples is not None else list(range(protocol.samples))
    for key, design in designs.items():
        rk = key if args.angle == 0 else f"{key}_phi{args.angle:g}"
        todo = [s for s in samples if not all(writer.has(design=rk, seed=seed, sample=s) for seed in protocol.seeds)]
        if not todo:
            common.log(f"{key}: all rows present")
            continue

        row_key = key if args.angle == 0 else f"{key}_phi{args.angle:g}"

        def progress(row, key=row_key):
            if writer.has(design=key, seed=row["seed"], sample=row["sample"]):
                return
            writer.write({"design": key, "protocol": "unbinarized" if args.unbinarized else
                          ("certification" if args.angle == 0 else f"certification, phi = {args.angle:g} deg"),
                          "res": row["nx"], "seed": row["seed"], "sample": row["sample"], "work": row["work"],
                          "peak_load": row["peak_stress"], "final_max_damage": row["final_max_damage"],
                          "damage_onset_displacement": row["damage_onset_strain"], "nx": row["nx"], "ny": row["ny"],
                          "cell_area": row["cell_area"], "specific_divisor": row["specific_divisor"],
                          "physical_fraction": row["physical_fraction"]})
            common.log(f"{key} seed {row['seed']} sample {row['sample']}: work {row['work']:.6e} "
                       f"peak {row['peak_stress']:.6e}")

        crax.certify({key: design}, protocol, angles=(args.angle,), samples=todo, progress=progress)
    writer.close()
    common.log(f"wrote {out / name}")


if __name__ == "__main__":
    main()
