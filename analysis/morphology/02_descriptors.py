#!/usr/bin/env python3
"""Step 2: morphometric descriptors of every structure of the library (SI "Morphometric descriptors").

Computes descriptors.describe() for the 264 cells of results/library.npz (designs, twins, motifs, random structures):
the 21 size-free descriptors of the SI table plus the size descriptors and a few auxiliary counts.
Inputs:  results/library.npz, results/library.csv (step 1).
Output:  results/descriptors.csv (one row per structure: library metadata followed by the descriptors; values rounded
         to 5 decimals; empty where a descriptor is undefined, e.g. no closed pores).

usage: python analysis/morphology/02_descriptors.py
"""
import argparse
import csv
import math
from pathlib import Path

import study
from descriptors import describe

PRINT = ("n_pores", "pore_d_cv", "pore_bimodality", "n_mean", "mu2", "z_mean", "strut_t_cv", "xi", "q2", "q6")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    a = ap.parse_args()
    meta, cells = study.load_library(a.results)
    rows = []
    for m in meta:
        d = describe(cells[m["id"]]); r = dict(m)
        r.update({k: (round(v, 5) if isinstance(v, float) and not math.isnan(v) else v) for k, v in d.items()})
        rows.append(r)
        if m["group"] != "random":
            print(f"{m['name']:28s} " + " ".join(f"{k}={d.get(k, float('nan')):.3g}" for k in PRINT), flush=True)
    keys = list(rows[0].keys()); keys += sorted({k for r in rows for k in r} - set(keys))
    with open(a.results / "descriptors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote descriptors.csv", len(rows))


if __name__ == "__main__":
    main()
