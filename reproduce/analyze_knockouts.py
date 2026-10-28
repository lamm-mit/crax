#!/usr/bin/env python3
"""Defect tolerance from the single-member knockouts: SI Table S20 and SI Fig. S10.

Produces, per design: the robustness r of each of the 12 sites (peak of the defected cell / peak of the intact cell on
the same realization, averaged over the 16 realizations), the mean and the worst site r, the fraction of fragile sites
(r < 0.8) and the between-site standard deviation (population, ddof 0); the pairwise Welch t tests of the designs'
12 site means; and, for CRAX-WU-LV against CRAX-WU, the difference of mean site r with a percentile bootstrap interval
over sites (20 000 resamples, seed 20261009) (SI Section S10.2).

Inputs: rows of ``knockouts.py`` (default ``data/knockouts/knockout_rows.csv``). Outputs:
``reproduce/results/knockouts/knockout_statistics.json``, ``tables.md``. Cost: seconds.

Example::

    python reproduce/analyze_knockouts.py [--rows reproduce/results/knockouts/knockout_rows.csv]
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as ss

import common

ORDER = ("simp_ku", "crax_wu_lv", "simp_komega", "voronoi_foam", "crax_wu", "squashed_honeycomb", "running_bond",
         "crax_womega")


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    args = ap.parse_args()
    rows = common.read_rows(args.rows or common.DATA / "knockouts" / "knockout_rows.csv")
    out = args.out or common.output_dir("knockouts", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    peak = defaultdict(dict)
    for r in rows:
        peak[r["design"]][(r["site"], int(r["seed"]), int(r["sample"]))] = float(r["peak_load"])
    res = {"designs": {}, "welch": {}}
    for key in [k for k in ORDER if k in peak] + [k for k in peak if k not in ORDER]:
        p = peak[key]
        fields = sorted({(s, j) for (site, s, j) in p if site == "intact"})
        sites = sorted({site for (site, _, _) in p if site != "intact"})
        per_site = {}
        for site in sites:
            ratios = [p[(site, s, j)] / p[("intact", s, j)] for (s, j) in fields if (site, s, j) in p]
            per_site[site] = float(np.mean(ratios))
        r = np.array(list(per_site.values()))
        res["designs"][key] = {"name": common.paper_name(key), "n_sites": len(r), "n_fields": len(fields),
                               "per_site_r": per_site, "r_mean_site": float(r.mean()), "r_worst_site": float(r.min()),
                               "fragile_fraction": float(np.mean(r < 0.8)),
                               "site_sd": float(r.std())}
    keys = list(res["designs"])
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            ra = np.array(list(res["designs"][a]["per_site_r"].values()))
            rb = np.array(list(res["designs"][b]["per_site_r"].values()))
            if len(ra) > 1 and len(rb) > 1:
                t, pv = ss.ttest_ind(ra, rb, equal_var=False)
                res["welch"][f"{a}|{b}"] = {"t": float(t), "p": float(pv)}
    # CRAX-WU-LV against CRAX-WU (main text, SI S10.2): difference of mean site r with a percentile bootstrap over
    # sites, the 12 sites of each design resampled independently
    if {"crax_wu_lv", "crax_wu"} <= set(keys):
        ra = np.array(list(res["designs"]["crax_wu_lv"]["per_site_r"].values()))
        rb = np.array(list(res["designs"]["crax_wu"]["per_site_r"].values()))
        rng = np.random.default_rng(20261009)
        ia, ib = rng.integers(0, ra.size, (20000, ra.size)), rng.integers(0, rb.size, (20000, rb.size))
        diff = ra[ia].mean(axis=1) - rb[ib].mean(axis=1)
        res["crax_wu_lv_minus_crax_wu"] = {"difference": float(ra.mean() - rb.mean()),
                                           "ci95_bootstrap_sites": [float(v) for v in np.percentile(diff, [2.5, 97.5])],
                                           "resamples": 20000, "seed": 20261009}
    common.write_json(out / "knockout_statistics.json", res)
    lines = ["Design | mean r | worst r | fragile sites | site s.d.", "---|---|---|---|---"]
    for k, d in sorted(res["designs"].items(), key=lambda kv: -kv[1]["r_mean_site"]):
        lines.append(f"{d['name']} | {d['r_mean_site']:.3f} | {d['r_worst_site']:.3f} | {d['fragile_fraction']:.2f} | "
                     f"{d['site_sd']:.3f}")
    lines += ["", "Welch t tests on the site means (design a vs b): t, p"]
    lines += [f"  {k}: t = {v['t']:+.2f}, p = {v['p']:.3g}" for k, v in res["welch"].items()]
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print("\n".join(lines[:12]))
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
