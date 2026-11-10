#!/usr/bin/env python3
"""Statistics of the virtual compact-tension specimens: SI Table S18 and the numbers of SI Figs. S9-S10.

Produces, per regime (l_ch/L = 1.64 and 0.103) and design: the area-weighted mean pore diameter d of the cell (cells),
the mean of the six direction means of K_Q / sqrt(d) with a 95 % t interval over the 4 realization-level means,
the worst and best direction means with their load directions phi = (L + 90) mod 180, the swing (max/min) and
CVaR_0.5 over the 24 tests; also K_Q per unit solid volume (the SENT normalization, quoted in the SI text) and the
CRAX-WΩ / design ratios (Fieller, exhaustive paired bootstrap; SI only: six directions are not a full rose).

K_Q = P f / sqrt(W) with the finite-element geometry factor of this specimen with the +-15-degree bearing arc,
f = 9.4292 at a/W = 0.5 (0.976 of the E399 value; ``data/cracked_specimens/compact_tension_calibration.json``); the rows
carry the E399 value, rescaled here by f_FEM / 9.6591 as in the original analysis. Pore diameter: pores of the binary
cell found on a 3 x 3 periodic tiling (4-connected void regions that do not touch the tiling border and whose
centroid lies in the central tile), d = 2 sqrt(A / pi), area-weighted mean sum(A d) / sum(A), in cells (100 pixels =
1 cell), used to 5 decimals as in the original analysis. The stored rows reproduce the table exactly.

Inputs: rows of ``compact_tension.py`` (default ``data/cracked_specimens/compact_tension_rows.csv``),
``designs/<key>/``. Outputs: ``reproduce/results/compact_tension/ct_statistics.json``, ``pore_sizes.csv``,
``tables.md``. Cost: seconds on a CPU.

Example::

    python reproduce/analyze_compact_tension.py [--rows reproduce/results/compact_tension/compact_tension_rows.csv]
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import common
from analyze_sent import T975, b_cvar, b_worst, boot_ratio, fieller, phi_of
from crax import statistics as S

LABELS = (0, 30, 60, 90, 120, 150)
N = 4
SEED = 424242
E399_F05 = 9.6591
DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon",
           "crax_mwomega")
#: Regime labels: production (l_ch/L = 1.64) and printed (l_ch/L = 0.103); rows of the recorded runs that use the
#: earlier labels micro / macro are read as well.
REGIME = {"production": "production", "printed": "printed", "micro": "production", "macro": "printed"}


def fem_factor() -> float:
    cal = json.loads((common.DATA / "cracked_specimens" / "compact_tension_calibration.json").read_text(encoding="utf-8"))
    return float(cal["arcs"]["15"]["f_fem_0p5"])


def pore_diameters(solid: np.ndarray, px_per_cell: float = 100.0) -> dict:
    """Number-mean and area-weighted mean equivalent pore diameter (cells) of a periodic binary cell."""
    ny, nx = solid.shape
    T = np.tile(~solid, (3, 3))
    lab, n = ndi.label(T, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    H, Wd = T.shape
    areas = []
    objs = ndi.find_objects(lab)
    centroids = ndi.center_of_mass(T, lab, range(1, n + 1))
    counts = np.bincount(lab.ravel())
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == Wd
        cy, cx = centroids[i]
        if not touches and ny <= cy < 2 * ny and nx <= cx < 2 * nx:
            areas.append(float(counts[i + 1]))
    A = np.array(areas)
    d = 2 * np.sqrt(A / math.pi)
    return {"n_pores": int(A.size), "pore_d_mean_cells": float(d.mean() / px_per_cell) if A.size else float("nan"),
            "pore_d_areaw_cells": float(np.sum(A * d) / np.sum(A) / px_per_cell) if A.size else float("nan"),
            "rho": float(solid.mean())}


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    args = ap.parse_args()
    rows = args.rows or common.DATA / "cracked_specimens" / "compact_tension_rows.csv"
    out = args.out or common.output_dir("compact_tension", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    f_ratio = fem_factor() / E399_F05
    pores, vol = {}, {}
    for key in DESIGNS:
        pores[key] = pore_diameters(common.binary_cell(key) > 0.5)
        vol[key] = pores[key]["rho"]          # raster solid fraction, as in the original analysis
    with open(out / "pore_sizes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["design", "n_pores", "pore_d_mean_cells", "pore_d_areaw_cells", "rho"])
        w.writeheader()
        for k, p in pores.items():
            w.writerow({"design": k, **p})

    K = defaultdict(lambda: np.full((len(LABELS), N), np.nan))
    for r in common.read_rows(rows):
        if int(r["seed"]) != SEED or r["design"] not in DESIGNS:
            continue
        L = int(float(r["angle_label_deg"]))
        if L in LABELS and int(r["sample"]) < N:
            K[(REGIME[r["regime"]], r["design"])][LABELS.index(L), int(r["sample"])] = float(r["K_Q_e399"]) * f_ratio
    res = {"f_fem": fem_factor(), "f_fem_over_e399": f_ratio, "pore_sizes": pores, "regimes": {}}
    lines = []
    regime_names = {"printed": "l_ch/L = 0.103", "production": "l_ch/L = 1.64"}
    for regime in sorted({k[0] for k in K}, key=lambda g: 0 if g == "printed" else 1):
        des, Ys = {}, {}
        for key in DESIGNS:
            Kq = K.get((regime, key))
            if Kq is None or np.isnan(Kq).any():
                continue
            d = round(pores[key]["pore_d_areaw_cells"], 5)      # the original analysis used d to 5 decimals
            Kn = Kq / math.sqrt(d)
            m = Kn.mean(1)
            iw, ib = int(m.argmin()), int(m.argmax())
            se = Kn.mean(0).std(ddof=1) / math.sqrt(N)
            des[key] = dict(name=common.paper_name(key), d=d, mean=float(m.mean()),
                            mean_ci95_t3=[float(Kn.mean(0).mean() - T975 * se), float(Kn.mean(0).mean() + T975 * se)],
                            worst=float(m[iw]), worst_phi=phi_of(LABELS[iw]), best=float(m[ib]),
                            best_phi=phi_of(LABELS[ib]), swing=float(m.max() / m.min()),
                            cvar50=float(S.cvar50(Kn.ravel())), mean_KQ=float(Kq.mean()),
                            mean_KQ_per_solid=float((Kq / vol[key]).mean()), direction_means=[float(v) for v in m])
            Ys[key] = Kn
        comp = {}
        if "crax_womega" in Ys:
            for key, Y in Ys.items():
                if key != "crax_womega":
                    comp[key] = {"mean": fieller(Ys["crax_womega"].mean(0), Y.mean(0)),
                                 "worst": boot_ratio(Ys["crax_womega"], Y, b_worst),
                                 "cvar50": boot_ratio(Ys["crax_womega"], Y, b_cvar),
                                 "wins": int((Ys["crax_womega"] > Y).sum())}
        res["regimes"][regime] = {"designs": des, "vs_womega_six_directions": comp}
        lines += [f"\n{regime_names.get(regime, regime)} ({regime})", "",
                  "Design | d | mean K_Q/sqrt(d) [95 % CI] | worst (phi) | best (phi) | swing | CVaR50 | K_Q per solid",
                  "---|---|---|---|---|---|---|---"]
        for key, x in des.items():
            lines.append(f"{x['name']} | {x['d']:.3f} | {x['mean']:.3f} [{x['mean_ci95_t3'][0]:.3f}, "
                         f"{x['mean_ci95_t3'][1]:.3f}] | {x['worst']:.3f} ({x['worst_phi']}) | {x['best']:.3f} "
                         f"({x['best_phi']}) | {x['swing']:.2f} | {x['cvar50']:.3f} | {x['mean_KQ_per_solid']:.3f}")
    common.write_json(out / "ct_statistics.json", res)
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
