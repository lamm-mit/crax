#!/usr/bin/env python3
"""Fracture-optimized against stiffness-optimal twins: SI Table S9 and the ratios of main-text Fig. 2b.

Produces, for every fracture-optimized variant (start: warm or uniform; objective: work or peak), the work and
peak-load ratios against the stiffness twin of the same problem on the deterministic field and as the geometric mean
over the four realizations, with the number of realizations in which the fracture twin is higher. The stiffness twin
is the one evaluated in the same run; runs without one (the uniform-start runs of bending, the cantilever and the
mixed-mode SENT) use the stiffness twin of the run with the same problem, mesh and window, which saw the same
realizations (same grid and seed). Variants shown in Fig. 2b: ``designs/standard_problems/<p>/<v>/metadata.json``
(``shown_in_fig2b``).

Inputs: rows of ``standard_problems.py`` (default ``data/standard_problems/twin_rows.csv``),
``configs/evaluation/standard_problems.json`` (``evaluation_runs``: windows). Outputs:
``reproduce/results/standard_problems/twin_ratios.json``, ``tables.md``. Cost: seconds.

Example::

    python reproduce/analyze_standard_problems.py [--rows reproduce/results/standard_problems/twin_rows.csv]
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common

PROBLEMS = ("vnotch_bending", "slot_notch_bending", "unnotched_bending", "sent_shear", "cantilever_bottom_corner",
            "precracked_cantilever", "l_bracket", "sent_mixed_mode", "cantilever_top_corner", "cantilever_mid_height")


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    args = ap.parse_args()
    rows = common.read_rows(args.rows or common.DATA / "standard_problems" / "twin_rows.csv")
    runs = common.load_config("standard_problems")["evaluation_runs"]
    window = {run: float(rec["max_displacement"]) for run, rec in runs.items()}
    data = defaultdict(dict)                    # (run, problem, variant) -> {sample: (work, peak)}
    for r in rows:
        data[(r["evaluation_run"], r["problem"], r["variant"])][r["sample"]] = (float(r["work"]), float(r["peak_load"]))
    out = args.out or common.output_dir("standard_problems", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    res = defaultdict(dict)
    for (run, problem, variant), vals in data.items():
        if variant == "stiffness_twin":
            continue
        ref = data.get((run, problem, "stiffness_twin"))
        ref_run = run
        if ref is None:
            for (run2, p2, v2), v in data.items():
                if p2 == problem and v2 == "stiffness_twin" and window.get(run2) == window.get(run):
                    ref, ref_run = v, run2
                    break
        if ref is None:
            continue
        samples = sorted(s for s in vals if s != "det" and s in ref)
        entry = {"evaluation_run": run, "stiffness_twin_run": ref_run}
        for i, metric in enumerate(("work", "peak_load")):
            ratios = np.array([vals[s][i] / ref[s][i] for s in samples])
            entry[metric] = {"det": vals["det"][i] / ref["det"][i] if "det" in vals and "det" in ref else None,
                             "geometric_mean": float(np.exp(np.mean(np.log(ratios)))) if ratios.size else None,
                             "won": int((ratios > 1).sum()), "n": int(ratios.size),
                             "per_field": ratios.tolist()}
        meta = common.DESIGNS / "standard_problems" / problem / variant / "metadata.json"
        entry["shown_in_fig2b"] = bool(json.loads(meta.read_text(encoding="utf-8")).get("shown_in_fig2b")) \
            if meta.exists() else False
        res[problem][f"{variant}@{run}"] = entry
    common.write_json(out / "twin_ratios.json", res)
    lines = ["Problem | variant (start, objective) | run | work: det. / 4 fields (won) | peak: det. / 4 fields (won)",
             "---|---|---|---|---"]
    for problem in [p for p in PROBLEMS if p in res]:
        for key, e in sorted(res[problem].items(), key=lambda kv: -kv[1]["work"]["det"]):
            v = key.split("@")[0].replace("_", ", ")
            f = lambda m: f"{e[m]['det']:.2f} / {e[m]['geometric_mean']:.2f} ({e[m]['won']})"
            bold = " (Fig. 2b)" if e["shown_in_fig2b"] else ""
            lines.append(f"{problem} | {v}{bold} | {e['evaluation_run']} | {f('work')} | {f('peak_load')}")
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
