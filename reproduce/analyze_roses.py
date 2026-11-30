#!/usr/bin/env python3
"""Statistics of the 12-direction roses: SI Tables S14, S15, S16 and S38 (main-text Fig. 3, SI Figs. S7 and S8).

Produces:
* ``rose_statistics.json`` (Tables S14-S16, Figs. S7 and S8): per design, the direction means of specific work, their
  mean, the worst direction, the swing (max/min direction mean), the noise-corrected coefficient of variation over
  directions with a 95 % bootstrap interval (2000 resamples of realizations, jointly across directions) and CVaR_0.5
  over all 12 x 16 simulations, the same swing and cv for peak stress; and CRAX-WΩ / design - 1 for the omnidirectional
  mean, the worst-direction mean and CVaR_0.5 over all simulations, with paired bootstrap intervals and sign-flip p
  values over whole realizations (10 000 each; unpaired for the regular hexagon), Holm-adjusted across the seven
  references.
* ``direction_dependence.json`` (Table S38, simulated rows, and Fig. 3): D, the noise-corrected standard deviation of
  the mean-log direction means (``crax.direction_dependence``), with its bias-centred bootstrap interval (20 000
  resamples of realizations, one index matrix shared by the square cells, an independent one for the hexagon), and the
  contrasts of CRAX-WΩ against the squashed honeycomb, the regular hexagon and running bond: Delta = D^2_ref -
  D^2_WΩ with a one-sided p for D_WΩ < D_ref, Holm over the 6 contrasts (work and peak stress), and the ratio
  D_WΩ / D_ref with a Fieller-type interval. With ``--stiffness FILE`` (output of ``roses.py --stiffness``) the
  Young's-modulus rows (deterministic; range over the x1-x3 block refinements).

Method notes: the estimators are those of ``crax.statistics`` (``rose_profile``, ``omnidirectional_comparison``,
``direction_dependence_contrasts``), which the ``crax certify`` command also calls. Specific work = work per unit
cell area / ``specific_value_divisor``. The random streams are those of
the paper's analysis (``default_rng(20261009)`` for Tables S14-S16 in the design order of ``common.ROSE_DESIGNS``;
``default_rng(20261012)`` for D), so the stored rows reproduce the stored statistics exactly for the production regime.
The l_ch/L = 0.103 block of Table S38 (``--regime printed``; every design at l = 0.025 L, the squashed honeycomb and
running bond from their matched-length re-run) was computed by the paper's analysis on the same D stream after the
production regime and its calibration; :func:`paper_stream_after_production_regime` replays the random draws of that
part (their number and shapes do not depend on the data), so the stored printed-regime rows reproduce the stored
block exactly as well.

Inputs: rows of ``roses.py`` (default ``data/directional/rose_rows.csv``; printed regime
``data/directional/rose_rows_printed_regime.csv``). Outputs: ``reproduce/results/roses/``. Cost: about a minute on a
CPU per regime (``--quick``: 500 resamples, no replay).

Examples::

    python reproduce/analyze_roses.py
    python reproduce/analyze_roses.py --rows reproduce/results/roses/rose_rows.csv --stiffness reproduce/results/roses/stiffness.json
    python reproduce/analyze_roses.py --regime printed       # SI Table S38, l_ch/L = 0.103 block (stored rows)
    python reproduce/analyze_roses.py --regime printed --rows reproduce/results/roses/rose_rows_printed_regime.csv
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common
from crax import statistics as S

ANGLES = list(range(0, 180, 15))
FIELDS = [(s, k) for s in (424242, 424243, 424244, 424245) for k in range(4)]
CANONICAL = ("running_bond", "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega",
             "regular_hexagon")
D_REFERENCES = ("squashed_honeycomb", "regular_hexagon", "running_bond")
D_CONTEXT = ("crax_wu", "simp_komega", "voronoi_foam")


def load(path: Path, vol: dict):
    """{design: (W, P)} with W, P arrays (12 angles, 16 realizations): specific work and peak per unit area."""
    cells = defaultdict(dict)
    for r in common.read_rows(path):
        area = float(r["ny"]) / float(r["nx"]) if r.get("nx") and r.get("ny") else 1.0
        cells[r["design"]][(int(float(r["angle_deg"])), int(r["seed"]), int(r["sample"]))] = (
            float(r["work"]) / area, float(r["peak_load"]) / area, float(r["work"]), float(r["peak_load"]))
    out = {}
    for key, c in cells.items():
        W = np.full((12, 16), np.nan)
        P = np.full((12, 16), np.nan)
        Wraw = np.full((12, 16), np.nan)
        Praw = np.full((12, 16), np.nan)
        for i, a in enumerate(ANGLES):
            for j, (s, k) in enumerate(FIELDS):
                if (a, s, k) in c:
                    w, p, wr, pr = c[(a, s, k)]
                    W[i, j], P[i, j], Wraw[i, j], Praw[i, j] = w / vol.get(key, 1.0), p, wr, pr
        if np.isnan(W).any():
            common.log(f"{key}: incomplete rose ({int(np.isnan(W).sum())} of 192 cells missing), skipped")
            continue
        out[key] = (W, P, Wraw, Praw)
    return out


def direction_dependence(Y: dict, unpaired: set, refs, rng, B: int) -> dict:
    """D of every design in ``Y`` and the contrasts of CRAX-WΩ against ``refs``
    (``crax.statistics.direction_dependence_contrasts``), with the paper names of the designs."""
    res = S.direction_dependence_contrasts(Y, "crax_womega", refs, unpaired=unpaired, n_resamples=B, rng=rng,
                                           angles=ANGLES)
    for q, per in res["designs"].items():
        res["designs"][q] = {k: dict(name=common.paper_name(k), **v) for k, v in per.items()}
    return res


def paper_stream_after_production_regime(rng, n: int = 16, n_dir: int = 12, B: int = 20000, BT: int = 4000,
                                         n_cal: int = 1000, b_cal: int = 2000, n_cal_bt: int = 600,
                                         bt_cal: int = 999):
    """Advance ``rng`` (``default_rng(20261012)``) past the draws that the paper's direction-dependence analysis made
    before its printed-regime block, so that the printed-regime bootstrap uses the paper's index matrices.

    The paper's analysis ran, on one stream: the production regime with seven designs (CRAX-WΩ, squashed honeycomb,
    regular hexagon, running bond, CRAX-WU, SIMP-KΩ, Voronoi foam; the hexagon unpaired) -- two index matrices,
    bootstrap-t draws for every design and every contrast against the three references, and a calibration study with
    log-normal and residual generators (single designs, design pairs at four configurations, bootstrap-t sizes) --
    then the phase-field-length check, then the printed regime. Only the numbers and shapes of the draws matter here,
    and none of them depends on the data, so the draws are repeated without their computations.
    """
    references = (("squashed_honeycomb", True), ("regular_hexagon", False), ("running_bond", True))

    def draw(kind, k):                       # one synthetic rose (k stacked designs)
        if kind == "lognormal":
            rng.standard_normal((k * n_dir, n))
        else:
            rng.integers(0, n, n)

    rng.integers(0, n, (B, n))
    rng.integers(0, n, (B, n))                                        # paired and unpaired index matrices
    for _ in range(2):                                                # work, peak stress
        for _ in range(7):
            rng.integers(0, n, (BT, n))                               # bootstrap-t of every design
        for _, paired in references:
            rng.integers(0, n, (BT, n))
            if not paired:
                rng.integers(0, n, (BT, n))
    for _ in range(2):                                                # calibration, per quantity
        for _ in range(1 + len(references)):                          # CRAX-WΩ and the references
            for kind in ("lognormal", "residual"):
                for _ in range(3):                                    # D_true = 0, 0.05, D_hat
                    for _ in range(n_cal):
                        draw(kind, 1)
                        rng.integers(0, n, (b_cal, n))
        for _, paired in references:
            for kind in ("lognormal", "residual"):
                for _ in range(4):                                    # four configurations
                    for _ in range(n_cal):
                        if paired:
                            draw(kind, 2)
                        else:
                            draw(kind, 1)
                            draw(kind, 1)
                        rng.integers(0, n, (b_cal, n))
                        if not paired:
                            rng.integers(0, n, (b_cal, n))
            for _ in range(n_cal_bt):                                 # bootstrap-t size (log-normal generator)
                if paired:
                    rng.standard_normal((2 * n_dir, n))
                else:
                    rng.standard_normal((n_dir, n))
                    rng.standard_normal((n_dir, n))
                rng.integers(0, n, (bt_cal, n))
                if not paired:
                    rng.integers(0, n, (bt_cal, n))
    rng.integers(0, n, (B, n))                                        # phase-field-length check
    return rng


def stiffness_rows(path: Path) -> dict:
    st = json.loads(Path(path).read_text(encoding="utf-8"))
    D = st["designs"]
    out = {}
    if "crax_womega" not in D:
        return out
    wo = D["crax_womega"]["per_refinement"]
    for key, d in D.items():
        if key == "crax_womega":
            continue
        per = d["per_refinement"]
        rat = [wo[f]["D_E"] / per[f]["D_E"] for f in per if f in wo]
        out[key] = {"name": d["name"], "D_E_crax_womega": D["crax_womega"]["D_E"],
                    "D_E_crax_womega_range": D["crax_womega"]["D_E_range"],
                    "D_E_ref": d["D_E"], "D_E_ref_range": d["D_E_range"], "ratio": D["crax_womega"]["D_E"] / d["D_E"],
                    "ratio_range": [min(rat), max(rat)]}
    return out


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None,
                    help="rose rows (default data/directional/rose_rows.csv; printed regime: "
                         "rose_rows_printed_regime.csv)")
    ap.add_argument("--regime", choices=("production", "printed"), default="production")
    ap.add_argument("--stiffness", type=Path, default=None, help="stiffness.json of roses.py --stiffness")
    args = ap.parse_args()
    B = 500 if args.quick else 10000
    default_rows = "rose_rows.csv" if args.regime == "production" else "rose_rows_printed_regime.csv"
    rows = args.rows or common.DATA / "directional" / default_rows
    vol = {}
    for folder in common.DESIGNS.iterdir():
        if (folder / "metadata.json").exists():
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if "specific_value_divisor" in meta:
                vol[folder.name] = float(meta["specific_value_divisor"])
    data = load(rows, vol)
    out = args.out or common.output_dir("roses", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.regime == "production" else "_printed_regime"

    if args.regime == "production":
        rng = np.random.default_rng(20261009)
        res = {"rows": str(rows), "designs": {}}
        order = [k for k in common.ROSE_DESIGNS if k in data]
        for key in order:
            W, P = data[key][0], data[key][1]
            res["designs"][key] = dict(name=common.paper_name(key),
                                       **S.rose_profile(W, P, rng, 200 if args.quick else 2000, angles=ANGLES))
        if "crax_womega" in data:
            refs = [k for k in order if k != "crax_womega"]
            for k in refs:
                res["designs"][k]["vs_womega"] = S.omnidirectional_comparison(
                    data["crax_womega"][0], data[k][0], paired=k != "regular_hexagon", n_resamples=B, rng=rng)
            for m in ("omni_mean", "worst", "cvar50_all"):
                fam = [k for k in refs if k in CANONICAL and res["designs"][k]["vs_womega"][m]["p"] is not None]
                for k, p in zip(fam, S.holm([res["designs"][k]["vs_womega"][m]["p"] for k in fam])):
                    res["designs"][k]["vs_womega"][m]["p_holm"] = float(p)
        common.write_json(out / "rose_statistics.json", res)
        lines = ["Design | mean | worst (deg) | swing | cv [95 % CI] | CVaR50 | peak swing | peak cv | "
                 "WΩ/design-1 mean, worst, CVaR50 (p_Holm)", "---|---|---|---|---|---|---|---|---"]
        for k, d in res["designs"].items():
            v = d.get("vs_womega", {})
            fv = lambda m: ("-" if m not in v else "ref ~0" if v[m]["rel"] is None
                            else f"{100 * v[m]['rel']:+.1f} % ({v[m].get('p_holm', v[m]['p']):.3f})")
            fs = lambda x: f"{x:.2f}" if x is not None else "inf"
            lines.append(f"{d['name']} | {1e3 * d['mean']:.3f} | {1e3 * d['worst']:.3f} ({d['worst_deg']}) | "
                         f"{fs(d['swing'])} | {d['cv']:.2f} [{d['cv_ci'][0]:.2f}, {d['cv_ci'][1]:.2f}] | "
                         f"{1e3 * d['cvar50_all']:.3f} | {fs(d['peak_swing'])} | {d['peak_cv']:.2f} | "
                         f"{fv('omni_mean')}, {fv('worst')}, {fv('cvar50_all')}")
        lines += ["", "Specific work (x1e-3) per direction (Table S16):", "Design | " + " | ".join(map(str, ANGLES))]
        for k, d in res["designs"].items():
            lines.append(d["name"] + " | " + " | ".join(f"{1e3 * v:.3f}" for v in d["angle_means"]))
        designs_D = ("crax_womega",) + D_REFERENCES + D_CONTEXT
    else:
        designs_D = ("crax_womega", "squashed_honeycomb", "running_bond", "crax_wu")
        lines = []

    Y = {k: (data[k][2], data[k][3]) for k in designs_D if k in data}
    if "crax_womega" in Y:
        refs = [r for r in (D_REFERENCES if args.regime == "production" else ("squashed_honeycomb", "running_bond"))]
        rng_d = np.random.default_rng(20261012)
        if args.regime == "printed" and not args.quick:
            paper_stream_after_production_regime(rng_d)
        dd = direction_dependence(Y, {"regular_hexagon"}, refs, rng_d, 2000 if args.quick else 20000)
        if args.stiffness:
            dd["stiffness"] = stiffness_rows(args.stiffness)
        common.write_json(out / f"direction_dependence{tag}.json", dd)
        lines += ["", f"Direction dependence D ({args.regime} regime; Table S38)",
                  "Quantity | Reference | D_WΩ (95 % CI) | D_ref (95 % CI) | ratio (95 % CI) | p_Holm",
                  "---|---|---|---|---|---"]
        hol = dict(zip(dd["multiplicity"]["keys"], dd["multiplicity"]["holm"]))
        for q in ("work", "peak"):
            for r, c in dd["contrasts"][q].items():
                dw, dr = dd["designs"][q]["crax_womega"], dd["designs"][q][r]
                ci = c["ratio_ci95"]
                lines.append(f"{q} | {common.paper_name(r)} | {dw['D']:.3f} ({dw['D_ci95'][0]:.3f}-{dw['D_ci95'][1]:.3f}) | "
                             f"{dr['D']:.3f} ({dr['D_ci95'][0]:.3f}-{dr['D_ci95'][1]:.3f}) | "
                             f"{c['ratio']:.2f} ({ci[0]:.2f}-{ci[1] if ci[1] is not None else 'inf'}) | {hol[f'{q}|{r}']:.4f}")
        for r, s in dd.get("stiffness", {}).items():
            lines.append(f"Young's modulus | {s['name']} | {s['D_E_crax_womega']:.3f} "
                         f"({s['D_E_crax_womega_range'][0]:.3f}-{s['D_E_crax_womega_range'][1]:.3f}) | "
                         f"{s['D_E_ref']:.3f} | {s['ratio']:.3f} "
                         f"({s['ratio_range'][0]:.3f}-{s['ratio_range'][1]:.3f}) | -")
    text = "\n".join(lines) + "\n"
    (out / f"tables{tag}.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
