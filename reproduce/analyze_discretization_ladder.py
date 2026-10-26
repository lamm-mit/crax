#!/usr/bin/env python3
"""Numbers of the discretization-bias study: SI Fig. S2 and the paragraph "Direction of the bias" of SI Section S5.

Produces: (a) the error of the mean absorbed work of each design under each load program relative to 272 x 6, against
the number of solves per window (steps x sweeps); (b) the ratio of the mean works of CRAX-WU-LV and SIMP-KU-LV; (c)
with advantage rows, the paired work advantage of CRAX-WU-LV over SIMP-KU-LV: mean paired difference over the
SIMP-KU-LV mean, paired bootstrap 95 % interval of the mean difference (10 000 resamples), two-sided sign-flip p
(20 000 flips) and the fraction of realizations improved. The original panel-c values are in
``data/protocol/paired_advantage.csv`` (computed from per-realization rows that are not in the repository; this script
recomputes them from new rows of ``discretization_ladder.py --panel advantage``).

Inputs: ``--rows`` factorial rows (default ``data/protocol/factorial_rows.csv``), ``--advantage-rows`` (optional).
Outputs: ``reproduce/results/discretization_ladder/ladder.json``, ``tables.md``. Cost: seconds.

Example::

    python reproduce/analyze_discretization_ladder.py
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

import common


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    ap.add_argument("--advantage-rows", type=Path, default=None)
    args = ap.parse_args()
    rows = common.read_rows(args.rows or common.DATA / "protocol" / "factorial_rows.csv")
    out = args.out or common.output_dir("discretization_ladder", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    work = defaultdict(list)
    for r in rows:
        work[(r["design"], int(r["steps"]), int(r["sweeps"]))].append(float(r["work"]))
    programs = sorted({(s, w) for (_, s, w) in work}, key=lambda p: p[0] * p[1])
    ref = (272, 6) if (272, 6) in programs else programs[-1]
    res = {"reference": f"{ref[0]}x{ref[1]}", "factorial": []}
    lines = [f"Program | solves | CRAX-WU-LV error vs {ref[0]} x {ref[1]} | SIMP-KU-LV error | work ratio CRAX / SIMP",
             "---|---|---|---|---"]
    for p in programs:
        m = {d: float(np.mean(work[(d, *p)])) for d in ("crax_wu_lv", "simp_ku_lv") if (d, *p) in work}
        e = {d: m[d] / float(np.mean(work[(d, *ref)])) - 1 for d in m}
        rec = {"program": f"{p[0]}x{p[1]}", "solves": p[0] * p[1], "mean_work": m, "error_vs_reference": e,
               "ratio": m["crax_wu_lv"] / m["simp_ku_lv"] if len(m) == 2 else None}
        res["factorial"].append(rec)
        lines.append(f"{p[0]} x {p[1]} | {p[0] * p[1]} | {100 * e.get('crax_wu_lv', float('nan')):+.1f} % | "
                     f"{100 * e.get('simp_ku_lv', float('nan')):+.1f} % | {rec['ratio']:.3f}")
    if args.advantage_rows:
        adv = defaultdict(dict)
        for r in common.read_rows(args.advantage_rows):
            adv[(int(r["steps"]), int(r["sweeps"]))][(r["design"], int(r["seed"]), int(r["sample"]))] = float(r["work"])
        res["advantage"] = []
        lines += ["", "Program | paired advantage [95 % CI] | p | improved", "---|---|---|---"]
        rng = np.random.default_rng(20261009)
        for p in sorted(adv, key=lambda q: q[0] * q[1]):
            keys = sorted({(s, k) for (d, s, k) in adv[p] if d == "crax_wu_lv" and ("simp_ku_lv", s, k) in adv[p]})
            a = np.array([adv[p][("crax_wu_lv", *k)] for k in keys])
            b = np.array([adv[p][("simp_ku_lv", *k)] for k in keys])
            d = a - b
            boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            flips = rng.choice((-1.0, 1.0), size=(20000, len(d)))
            pval = float(np.mean(np.abs((flips * d).mean(1)) >= abs(d.mean())))
            rec = {"program": f"{p[0]}x{p[1]}", "n_pairs": len(d), "relative_improvement": float(d.mean() / b.mean()),
                   "ci": [float(np.percentile(boot, 2.5) / b.mean()), float(np.percentile(boot, 97.5) / b.mean())],
                   "signflip_p_two_sided": pval, "pairs_improved_fraction": float(np.mean(d > 0))}
            res["advantage"].append(rec)
            lines.append(f"{p[0]} x {p[1]} | {100 * rec['relative_improvement']:+.1f} % [{100 * rec['ci'][0]:+.1f}, "
                         f"{100 * rec['ci'][1]:+.1f}] | {pval:.4f} | {rec['pairs_improved_fraction']:.2f}")
    common.write_json(out / "ladder.json", res)
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
