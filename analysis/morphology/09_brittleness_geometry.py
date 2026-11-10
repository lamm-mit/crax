#!/usr/bin/env python3
"""Geometry against the brittleness of optimization (SI Section "Morphometric descriptors", paragraph "Geometry and
brittleness"; main-text Discussion and contribution list).

Pore count per cell, mean pore diameter and mean strut thickness (descriptors.describe: periodic 3 x 3 tiling, central
copy; lengths in % of the cell edge) of the designs optimized at l_ch/L = 1.64 (CRAX-WΩ, the three further runs of its
recipe, CRAX-WU, CRAX-WU-LV) and at l_ch/L = 0.10 (CRAX-MWΩ, CRAX-MPΩ and both with the 0.6 % strain window). Library
cells use the library's binarization (support rule; physical density 0.5 for the l_ch/L = 0.10 runs); the three seed
runs use their certified binary design (designs/crax_womega_seed200x/design.npy, support rule).

Output: results/brittleness_geometry.csv (one row per design). Cost: seconds on a CPU.
"""
import csv

import numpy as np

import study
from descriptors import describe

LIB = [("crax_womega", 1.64), ("crax_wu", 1.64), ("crax_wu_lv", 1.64), ("crax_mwomega", 0.10),
       ("crax_mwomega_0p6", 0.10), ("crax_mpomega", 0.10), ("crax_mpomega_0p6", 0.10)]
SEEDS = [("crax_womega_seed2001", 1.64), ("crax_womega_seed2002", 1.64), ("crax_womega_seed2003", 1.64)]


def main():
    _, lib = study.load_library()
    rows = []
    for key, lch in LIB + SEEDS:
        img = lib[key] if key in lib else np.load(study.REPO / "designs" / key / "design.npy") > 0.5
        d = describe(np.asarray(img, bool))
        t = d.get("strut_t_mean", np.nan)
        rows.append(dict(design=key, lch_over_L=lch, solid_fraction=round(d["phi"], 4), pores_per_cell=d["n_pores"],
                         pore_diameter_pct=round(d.get("pore_d_mean", np.nan), 2), strut_thickness_pct=round(t, 2),
                         strut_thickness_over_lch=round(t / 100 / lch, 3)))
        print(f"{key:24s} l_ch/L {lch:.2f}  pores {d['n_pores']:5.1f}  pore d {d.get('pore_d_mean', np.nan):5.1f}  "
              f"t {t:5.2f} % ({t / 100 / lch:.3f} l_ch)")
    with open(study.RESULTS / "brittleness_geometry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
