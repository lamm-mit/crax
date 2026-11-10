#!/usr/bin/env python3
"""Statistics of the supercells: the scale ladder (main-text Fig. 6g, SI Fig. S6) and the supercell roses (SI Fig. S8b).

Produces, per design and supercell size: the specific absorbed work per cell (x 1e-3) and the specific peak stress per
cell, mean and standard error over the 4 realizations, specific values divided by the mean physical density of the
cell at beta 1024 (``LADDER_DIVISOR``, the values of the paper's ladder; the regular hexagon also by
its cell area 1.73: values per unit area of the square cell); the ratio
of the 1 x 1 to the 16 x 16 work per cell; and each design's work advantage over SIMP-KU as the paired geometric mean
of the per-realization ratios (matched fields; fields won). With rows at several angles (``supercells.py --angles``),
the per-angle means, the mean of the direction means, the worst direction and the swing of each supercell rose.

The paper's ladder combined rows of several evaluation runs (``LADDER_SOURCE``, as listed in
``data/scale_transfer/scale_ladder.csv``); new rows from ``supercells.py`` carry ``evaluation_run = reproduce``.

Inputs: rows (default ``data/scale_transfer/supercell_rows.csv``), ``designs/<key>/``. Outputs:
``reproduce/results/supercells/scale_ladder.csv``, ``supercell_statistics.json``, ``tables.md``. Cost: seconds.

Example::

    python reproduce/analyze_supercells.py [--rows reproduce/results/supercells/supercell_rows.csv]
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import common
import crax

TILINGS = ("1x1", "2x2", "4x4", "8x8", "16x16")
_small = {"1x1": "supercell_small", "2x2": "supercell_small", "4x4": "supercell_small"}
_gap = {"1x1": "supercell_gap", "2x2": "supercell_gap", "4x4": "supercell_gap"}
_rose = {"8x8": "supercell_rose_8x8_deg000", "16x16": "supercell_rose_16x16_deg000"}
_big = {"8x8": "supercell_8x8", "16x16": "supercell_16x16"}
#: evaluation run of each (design, size) in the paper's ladder
LADDER_SOURCE = {
    "simp_ku": {**_small, **_big}, "running_bond": {**_small, **_big}, "crax_wu_lv": {**_small, **_big},
    "simp_komega": {**_gap, "8x8": "supercell_simp_komega_8x8", "16x16": "supercell_simp_komega_16x16"},
    "regular_hexagon": {"1x1": "supercell_hexagon_ladder", "2x2": "supercell_hexagon_ladder",
                        "4x4": "supercell_rose_4x4_deg000", **_rose},
    "squashed_honeycomb": {**_small, **_rose}, "crax_wu": {**_small, **_rose}, "crax_womega": {**_gap, **_rose},
    "crax_wu_certification_steps": dict(_rose), "crax_womega_certification_steps": dict(_rose),
}


#: physical fractions used by the paper's ladder (mean physical density at beta 1024, as rounded there; the hexagon
#: computed); designs not listed use their computed physical density
LADDER_DIVISOR = {"crax_womega": 0.357178, "crax_wu": 0.3539, "crax_wu_lv": 0.3679, "simp_ku": 0.3504,
                  "running_bond": 0.384033, "squashed_honeycomb": 0.350586,
                  "crax_womega_certification_steps": 0.3503, "crax_wu_certification_steps": 0.3508,
                  "simp_komega": 0.3508}


def physical_fraction(key: str) -> float:
    if key in LADDER_DIVISOR:
        return LADDER_DIVISOR[key]
    design = crax.load_design(common.DESIGNS / key)
    return float(np.mean(crax.physical_density(design, crax.Problem(), beta=1024.0)))


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    args = ap.parse_args()
    rows_path = args.rows or common.DATA / "scale_transfer" / "supercell_rows.csv"
    rows = common.read_rows(rows_path)
    out = args.out or common.output_dir("supercells", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in rows:
        angle = float(r.get("angle_deg") or 0.0)
        groups[(r["design"], r["tiling"], angle, r["evaluation_run"])].append(r)
    rho, area = {}, {}
    ladder, by_field = [], {}
    designs = sorted({k[0] for k in groups}, key=lambda d: list(LADDER_SOURCE).index(d) if d in LADDER_SOURCE else 99)
    for d in designs:
        rho[d] = physical_fraction(d)
        area[d] = 1.73 if d == "regular_hexagon" else 1.0
        for t in TILINGS:
            run = LADDER_SOURCE.get(d, {}).get(t)
            sel = groups.get((d, t, 0.0, run)) if run else None
            if not sel:
                sel = groups.get((d, t, 0.0, "reproduce"))
            if not sel:
                continue
            sel = sorted(sel, key=lambda r: (int(r["seed"]), int(r["sample"])))
            w = np.array([float(r["work_per_cell"]) for r in sel]) / area[d] / rho[d]
            p = np.array([float(r["peak_load_per_cell"]) for r in sel]) / area[d] / rho[d]
            n = len(sel)
            se = lambda v: float(v.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            ladder.append({"design": d, "paper_name": common.paper_name(d), "tiling": t, "cells": int(sel[0]["cells"]),
                           "n": n, "spec_work_per_cell_x1e3": 1e3 * w.mean(), "se_work": 1e3 * se(w),
                           "spec_peak_per_cell": p.mean(), "se_peak": se(p), "evaluation_run": sel[0]["evaluation_run"],
                           "physical_fraction": rho[d]})
            by_field[(d, t)] = {(int(r["seed"]), int(r["sample"])): v for r, v in zip(sel, w)}
    with open(out / "scale_ladder.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ladder[0]))
        wr.writeheader()
        wr.writerows(ladder)
    advantage = {}
    for d in designs:
        if d == "simp_ku":
            continue
        for t in TILINGS:
            a, b = by_field.get((d, t)), by_field.get(("simp_ku", t))
            if a and b and set(a) == set(b) and d != "regular_hexagon":
                ratios = np.array([a[k] / b[k] for k in sorted(a)])
                advantage.setdefault(d, {})[t] = {"geometric_mean": float(np.exp(np.mean(np.log(ratios)))),
                                                  "won": int((ratios > 1).sum()), "n": len(ratios)}
    roses = {}
    angled = defaultdict(dict)
    for (d, t, angle, run), sel in groups.items():
        if run == "reproduce":
            angled[(d, t)][angle] = sel
    for (d, t), per in angled.items():
        if len(per) < 2:
            continue
        angs = sorted(per)
        mw = np.array([np.mean([float(r["work_per_cell"]) for r in per[a]]) for a in angs]) / area[d] / rho[d]
        mp = np.array([np.mean([float(r["peak_load_per_cell"]) for r in per[a]]) for a in angs]) / area[d] / rho[d]
        roses[f"{d}/{t}"] = {"angles": angs, "work_x1e3": (1e3 * mw).tolist(), "work_mean_x1e3": 1e3 * mw.mean(),
                             "work_worst_x1e3": 1e3 * mw.min(), "work_worst_deg": angs[int(mw.argmin())],
                             "work_swing": float(mw.max() / mw.min()), "peak_mean": mp.mean(), "peak_swing": float(mp.max() / mp.min())}
    common.write_json(out / "supercell_statistics.json", {"rows": str(rows_path), "ladder": ladder,
                                                          "advantage_over_simp_ku": advantage, "roses": roses})
    lines = ["Design | size | n | specific work per cell (1e-3) +- se | specific peak per cell +- se", "---|---|---|---|---"]
    for L in ladder:
        lines.append(f"{L['paper_name']} | {L['tiling']} | {L['n']} | {L['spec_work_per_cell_x1e3']:.4f} +- "
                     f"{L['se_work']:.4f} | {L['spec_peak_per_cell']:.4f} +- {L['se_peak']:.4f}")
    lines += ["", "Work per cell, 1 x 1 / 16 x 16:"]
    for d in designs:
        v = {L["tiling"]: L["spec_work_per_cell_x1e3"] for L in ladder if L["design"] == d}
        if "1x1" in v and "16x16" in v:
            lines.append(f"  {common.paper_name(d)}: {v['1x1'] / v['16x16']:.2f}")
    lines += ["", "Work advantage over SIMP-KU (paired geometric mean, fields won):"]
    for d, a in advantage.items():
        lines.append(f"  {common.paper_name(d)}: " + ", ".join(f"{t} {x['geometric_mean']:.2f} ({x['won']}/{x['n']})"
                                                           for t, x in a.items()))
    for k, r in roses.items():
        lines.append(f"rose {k}: mean {r['work_mean_x1e3']:.3f}, worst {r['work_worst_x1e3']:.3f} "
                     f"({r['work_worst_deg']}), swing {r['work_swing']:.2f}")
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
