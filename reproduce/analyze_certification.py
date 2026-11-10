#!/usr/bin/env python3
"""Statistics of the uniaxial certification: SI Tables S5, S6 and S7 (and the numbers of main-text Fig. 2d,e).

Produces: for each uniaxial anchor (CRAX-WU, then CRAX-WU-LV) the relative difference anchor / reference - 1 of the
mean and of CVaR_0.5 of specific work over the 48 paired realizations, with paired bootstrap 95 % intervals (10 000
resamples), two-sided sign-flip p values (10 000 flips) Holm-adjusted across the seven references, realizations won,
and the relative specific peak stress (Tables S5-S6; the regular hexagon, on its own realizations, by an unpaired
bootstrap and a label-permutation test). ``--unbinarized``: Table S7, CRAX-WU-LV against four baselines before
binarization (absorbed work at volume fraction 0.35).

Method (``crax.statistics``): specific work = work per unit cell area / ``specific_value_divisor`` of the design's
metadata (hexagon: per unit area, area ny/nx). One random stream, ``numpy.random.default_rng(20261009)``, is shared
by every comparison in table order (CRAX-WU table first, references in the order running bond, squashed honeycomb,
Voronoi foam, SIMP-KU-LV, SIMP-KU, SIMP-KΩ, regular hexagon, then the other CRAX anchor), and realizations are ordered
as in the original analysis (seed and sample as strings), so the stored rows reproduce the paper's intervals and p
values exactly. Table S7 used the paired bootstrap of the mean difference scaled by the reference mean (interval of
mean(a - b) / mean(b)) and a sign-flip test of the mean difference, with a random stream that was not recorded: its
relative values, wins and peaks are reproduced exactly, its intervals and p values to Monte Carlo error.

Inputs: rows of ``certify.py`` (default: the paper's rows, ``data/certification/certification_rows.csv`` or
``unbinarized_certification_rows.csv``). Outputs: ``reproduce/results/certification/statistics_anchor_<key>.json``
(same layout as ``data/certification/statistics_anchor_<key>.json``) and ``tables.md``. Cost: seconds on a CPU
(the hexagon's 10 000-permutation loop dominates). ``--quick`` uses 500 resamples.

Examples::

    python reproduce/analyze_certification.py                       # paper rows -> Tables S5, S6
    python reproduce/analyze_certification.py --rows reproduce/results/certification/rows.csv
    python reproduce/analyze_certification.py --unbinarized         # Table S7
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common
from crax import statistics as S

UNBINARIZED_REFS = ("simp_ku", "simp_komega", "running_bond", "squashed_honeycomb")


def divisors() -> dict:
    out = {}
    for folder in common.DESIGNS.iterdir():
        meta_path = folder / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "specific_value_divisor" in meta:
                out[folder.name] = float(meta["specific_value_divisor"])
    return out


def load_rows(path: Path) -> dict:
    """{design: {(seed, sample) as strings: (work per area, peak per area)}}"""
    data = defaultdict(dict)
    for r in common.read_rows(path):
        area = float(r["ny"]) / float(r["nx"]) if r.get("nx") and r.get("ny") else 1.0
        data[r["design"]][(str(r["seed"]), str(r["sample"]))] = (float(r["work"]) / area,
                                                                 float(r["peak_load"]) / area)
    return data


def anchor_table(anchor: str, data: dict, vol: dict, rng, n_resamples: int, refs=None, res=None) -> dict:
    """refs=None: the seven references and the other anchor; refs=EXTRA with res: add those references to an existing
    table and redo Holm over all eight references."""
    keys = sorted(data[anchor])
    a = np.array([data[anchor][k][0] for k in keys]) / vol[anchor]
    pa = np.array([data[anchor][k][1] for k in keys]) / vol[anchor]
    extend = res is not None
    if not extend:
        res = {"anchor_label": anchor, "anchor_name": common.paper_name(anchor), "volumes": vol,
               "anchor": {"mean": float(a.mean()), "cvar50": float(S.cvar50(a)), "n": len(a)}, "refs": {}}
    other = [] if extend else [k for k in common.CERTIFICATION_ANCHORS if k != anchor]
    for ref in list(refs or common.CERTIFICATION_REFERENCES) + other:
        if ref not in data:
            common.log(f"{ref}: no rows, skipped")
            continue
        rk = sorted(data[ref])
        b_all = np.array([data[ref][k][0] for k in rk]) / vol[ref]
        pb = np.array([data[ref][k][1] for k in rk]) / vol[ref]
        rec = {"name": common.paper_name(ref), "n": len(rk), "mean": float(b_all.mean()),
               "cvar50": float(S.cvar50(b_all))}
        if ref == "regular_hexagon":
            rec["vs_anchor"] = S.unpaired_comparison(a, b_all, n_resamples=n_resamples, rng=rng)
        else:
            b = np.array([data[ref][k][0] for k in keys]) / vol[ref]
            rec["vs_anchor"] = S.paired_comparison(a, b, n_resamples=n_resamples, rng=rng)
            rec["won_work"] = int(np.sum(a > b))
            rec["won_peak"] = int(np.sum(pa > np.array([data[ref][k][1] for k in keys]) / vol[ref]))
        rec["peak_rel"] = float(pa.mean() / pb.mean() - 1)
        res["refs"][ref] = rec
    family = [r for r in common.CERTIFICATION_REFERENCES + (common.CERTIFICATION_EXTRA if extend else ())
              if r in res["refs"]]
    for stat in ("mean", "cvar50"):
        for ref, p in zip(family, S.holm([res["refs"][r]["vs_anchor"][stat]["p"] for r in family])):
            res["refs"][ref]["vs_anchor"][stat]["p_holm"] = float(p)
    return res


def paired_difference(a, b, n_resamples: int, rng) -> dict:
    """Table S7 statistics: rel = mean(a) / mean(b) - 1 with the paired bootstrap interval of mean(a - b) / mean(b)
    and the two-sided sign-flip p of the mean difference."""
    n = len(a)
    d = a - b
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = d[idx].mean(1) / b.mean()
    flips = rng.choice((-1.0, 1.0), size=(n_resamples, n))
    p = (1 + np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean()))) / (n_resamples + 1)
    return {"rel": float(a.mean() / b.mean() - 1), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": float(p)}


def unbinarized_table(data: dict, rng, n_resamples: int) -> dict:
    anchor = "crax_wu_lv"
    keys = sorted(data[anchor])
    a = np.array([data[anchor][k][0] for k in keys])
    pa = np.array([data[anchor][k][1] for k in keys])
    res = {"anchor": anchor, "note": "absorbed work at volume fraction 0.35 (not specific), 48 paired realizations",
           "refs": {}}
    for ref in UNBINARIZED_REFS:
        if ref not in data:
            continue
        b = np.array([data[ref][k][0] for k in keys])
        pb = np.array([data[ref][k][1] for k in keys])
        res["refs"][ref] = {"name": common.paper_name(ref),
                            "vs_anchor": {"mean": paired_difference(a, b, n_resamples, rng)},
                            "won_work": int(np.sum(a > b)), "peak_rel": float(pa.mean() / pb.mean() - 1),
                            "won_peak": int(np.sum(pa > pb))}
    fam = list(res["refs"])
    for ref, p in zip(fam, S.holm([res["refs"][r]["vs_anchor"]["mean"]["p"] for r in fam])):
        res["refs"][ref]["vs_anchor"]["mean"]["p_holm"] = float(p)
    return res


def fmt(d):
    return f"{100 * d['rel']:+.1f} % [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None, help="certification rows (default: the paper's rows in data/)")
    ap.add_argument("--unbinarized", action="store_true", help="SI Table S7")
    args = ap.parse_args()
    n_res = 500 if args.quick else 10000
    rows = args.rows or (common.DATA / "certification" /
                         ("unbinarized_certification_rows.csv" if args.unbinarized else "certification_rows.csv"))
    data = load_rows(rows)
    out = args.out or common.output_dir("certification", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261009)
    lines = []
    if args.unbinarized:
        res = unbinarized_table(data, rng, n_res)
        common.write_json(out / "statistics_unbinarized.json", res)
        lines += ["CRAX-WU-LV vs (unbinarized) | Rel. work [95 % CI] | p | p_Holm | won | rel. peak (won)", "---|---|---|---|---|---"]
        for ref, r in res["refs"].items():
            m = r["vs_anchor"]["mean"]
            lines.append(f"{r['name']} | {fmt(m)} | {m['p']:.4f} | {m['p_holm']:.4f} | {r['won_work']}/48 | "
                         f"{100 * r['peak_rel']:+.1f} % ({r['won_peak']}/48)")
    else:
        vol = divisors()
        vol["running_bond_phi90"] = vol["running_bond"]          # same cell, loaded along its bricks
        tables = {}
        for anchor in common.CERTIFICATION_ANCHORS:          # CRAX-WU first: the shared stream runs in table order
            if anchor not in data:
                common.log(f"anchor {anchor} has no rows, skipped")
                continue
            tables[anchor] = anchor_table(anchor, data, vol, rng, n_res)
        for anchor, res in tables.items():                    # then the extra reference(s), Holm over all eight
            if any(r in data for r in common.CERTIFICATION_EXTRA):
                anchor_table(anchor, data, vol, rng, n_res, refs=common.CERTIFICATION_EXTRA, res=res)
        for anchor, res in tables.items():
            res["rows"] = str(rows.relative_to(common.REPO)) if rows.is_relative_to(common.REPO) else str(rows)
            common.write_json(out / f"statistics_anchor_{anchor}.json", res)
            lines += [f"\n{res['anchor_name']} (specific work, mean {1e3 * res['anchor']['mean']:.4f}e-3, "
                      f"n {res['anchor']['n']})", "",
                      "Reference | mean rel. [95 % CI] | p_Holm | won | CVaR50 rel. [95 % CI] | p_Holm | peak (won)",
                      "---|---|---|---|---|---|---"]
            for ref, r in res["refs"].items():
                m, c = r["vs_anchor"]["mean"], r["vs_anchor"]["cvar50"]
                ph = lambda d: f"{d['p_holm']:.3f}" if "p_holm" in d else f"{d['p']:.3f}*"
                lines.append(f"{r['name']} | {fmt(m)} | {ph(m)} | {r.get('won_work', '-')}/48 | {fmt(c)} | {ph(c)} | "
                             f"{100 * r['peak_rel']:+.1f} % ({r.get('won_peak', '-')}/48)")
    text = "\n".join(lines) + "\n"
    (out / ("tables_unbinarized.md" if args.unbinarized else "tables.md")).write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
