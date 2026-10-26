#!/usr/bin/env python3
"""Step 3: morphological class and fingerprints of each design in the standardized descriptor space
(SI "Morphometric descriptors": kNN-7 class, fingerprints, Table "Morphometric descriptors of the three main-text designs
against random foams"; main-text Fig. 5b).

Distances are Euclidean over the 21 size-free descriptors after the log transforms and the robust standardization of
study.load_descriptor_space() (median / IQR over the reference pool = 240 random structures + 7 motifs).
Per design, twin and motif:
  class         vote of the 7 nearest neighbors among random structures and motifs (column knn7, majority first)
  nearest motif the nearest of the six canonical motifs of the motif-distance score, its distance and the percentile of
                that distance among the 240 random structures (low = closer to the motifs than random structures are)
  typicality    for each random family, distance to the nearest member and the share of members at least that isolated
                from their own family (p_<family>); the most typical family
Fingerprint: a descriptor of a design that lies outside the 5-95 % range of the design's own majority family. The
percentile is P = 100 (N_< + N_=/2) / N over the N family members for which the descriptor is defined.

Inputs:  results/descriptors.csv (step 2), results/library.csv.
Outputs: results/descriptor_classes.csv        designs, twins and motifs: class vote, nearest motif, typicality, size
         results/descriptor_fingerprints.csv   designs: every descriptor's percentile within the majority family
         results/descriptor_values_table.csv   the SI table: the three main-text designs against random bimodal foams (BF)
                                               and random Voronoi foams (VF)
         results/descriptor_summary.json       spread of the nearest-motif distance among the random structures

usage: python analysis/morphology/03_descriptor_classes.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import study
from study import FAMILIES, SHAPE, SIZE


def percentile_in(ref, v):
    """P = 100 (N_< + N_=/2) / N over the defined members of ref."""
    return float((ref < v).mean() * 100 + 0.5 * (ref == v).mean() * 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    a = ap.parse_args()
    d, Z, pool = study.load_descriptor_space(a.results); Zv = Z.values
    lib = d.index[d["group"] == "motif"].tolist()
    bio = d.index[(d["group"] == "motif") & (d["sub"] == "bio-inspired")].tolist()
    rnd = d.index[d["group"] == "random"].tolist()
    D = np.sqrt(((Zv[:, None, :] - Zv[None, :, :]) ** 2).sum(-1))
    dlib_rnd = np.array([D[i, bio].min() for i in rnd])
    # family typicality: distance to the nearest family member, against the family's own within-family nearest-member
    # distances (p = share of members at least that isolated; robust in 21 dimensions where Mahalanobis is not)
    fam_idx = {f: d.index[d["family"] == f].tolist() for f in FAMILIES}
    fam_nn = {f: np.array([min(D[x, y] for y in idx if y != x) for x in idx]) for f, idx in fam_idx.items()}
    ref = rnd + lib
    rows = []
    for i in d.index[d["group"].isin(["design", "twin", "motif"])]:
        j_lib = min([b for b in bio if b != i], key=lambda b: D[i, b]); dl = D[i, j_lib]
        pct = float((dlib_rnd < dl).mean() * 100)
        typ = {}
        for f, idx in fam_idx.items():
            md = min(D[i, b] for b in idx if b != i); typ[f] = (md, float((fam_nn[f] >= md).mean()))
        best = max(typ, key=lambda f: (typ[f][1], -typ[f][0]))
        nn = sorted([r for r in ref if r != i], key=lambda r: D[i, r])[:7]
        votes = pd.Series([d.loc[r, "family"] if d.loc[r, "group"] == "random" else "motif:" + d.loc[r, "name"] for r in nn]).value_counts()
        rows.append(dict(id=d.loc[i, "id"], name=d.loc[i, "name"], group=d.loc[i, "group"], nearest_motif=d.loc[j_lib, "name"],
                         d_motif=round(dl, 3), d_motif_random_pct=round(pct, 1), typical_family=best, typical_p=round(typ[best][1], 3),
                         typical_nn_dist=round(typ[best][0], 2), **{f"p_{f}": round(typ[f][1], 3) for f in FAMILIES},
                         knn7=", ".join(f"{k} {v}" for k, v in votes.items()), **{c: d.loc[i, c] for c, _ in SIZE}))
    T = pd.DataFrame(rows); T.to_csv(a.results / "descriptor_classes.csv", index=False)

    # fingerprints: each design against its own majority family (skipped when the majority is a motif)
    fp_rows = []
    for _, r in T[T["group"] == "design"].iterrows():
        fam_major = r["knn7"].split(",")[0].rsplit(" ", 1)[0]
        if fam_major not in FAMILIES:
            continue
        i = d.index[d["id"] == r["id"]][0]; ref_f = d[d["family"] == fam_major]
        for c, lab, _ in SHAPE:
            v = d.loc[i, c]; ref_v = ref_f[c].astype(float).dropna()
            if pd.isna(v) or len(ref_v) < 10:
                continue
            pct = percentile_in(ref_v, v)
            fp_rows.append(dict(id=r["id"], design=r["name"], family=fam_major, descriptor=c, label=lab, value=round(float(v), 4),
                                family_median=round(float(ref_v.median()), 4), family_p5=round(float(ref_v.quantile(0.05)), 4),
                                family_p95=round(float(ref_v.quantile(0.95)), 4), percentile=round(pct, 1),
                                outside_5_95=bool(pct < 5 or pct > 95)))
    FP = pd.DataFrame(fp_rows); FP.to_csv(a.results / "descriptor_fingerprints.csv", index=False)

    # SI table: untransformed values of the three main-text designs, percentiles among bimodal and Voronoi foams
    tab = []
    fams = {"BF": "bimodal_foam", "VF": "lloyd_voronoi"}
    for c, lab, _ in SHAPE:
        row = dict(descriptor=c, label=lab)
        for key, f in fams.items():
            ref_v = d.loc[d["family"] == f, c].astype(float).dropna()
            row[f"{key}_p5"] = round(float(np.percentile(ref_v, 5)), 4); row[f"{key}_p95"] = round(float(np.percentile(ref_v, 95)), 4)
            row[f"{key}_n"] = int(len(ref_v))
        for i in study.MAIN_TEXT:
            v = float(d.loc[d["id"] == i, c].iloc[0]); row[f"{i}_value"] = round(v, 4)
            for key, f in fams.items():
                ref_v = d.loc[d["family"] == f, c].astype(float).dropna()
                row[f"{i}_P_{key}"] = round(percentile_in(ref_v, v), 1)
        tab.append(row)
    pd.DataFrame(tab).to_csv(a.results / "descriptor_values_table.csv", index=False)

    json.dump(dict(random_d_motif=dict(median=float(np.median(dlib_rnd)), p5=float(np.percentile(dlib_rnd, 5)),
                                       p95=float(np.percentile(dlib_rnd, 95))),
                   descriptors=[c for c, _, _ in SHAPE]),
              open(a.results / "descriptor_summary.json", "w"), indent=1)

    print("FINGERPRINTS (descriptor outside the 5-95 % range of the design's majority random family):")
    for dz, g in FP[FP["outside_5_95"]].groupby("design", sort=False):
        print(f"  {dz:22s} vs {g['family'].iloc[0]:22s}: " + "; ".join(
            f"{x.descriptor} {x.value:g} (family {x.family_p5:g}-{x.family_p95:g}, pct {x.percentile:.0f})" for x in g.itertuples()))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T[["name", "nearest_motif", "d_motif", "d_motif_random_pct", "typical_family", "typical_p", "knn7"]].to_string(index=False))
    print(f"random structures, nearest-motif distance: median {np.median(dlib_rnd):.2f}, "
          f"5-95 % {np.percentile(dlib_rnd, 5):.2f}-{np.percentile(dlib_rnd, 95):.2f}")


if __name__ == "__main__":
    main()
