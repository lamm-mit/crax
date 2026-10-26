#!/usr/bin/env python3
"""Step 5: motif-distance scores with random controls, class votes and Mantel tests (SI "Image embeddings", Table
"Motif-distance scores with random controls"; main-text Fig. 5a). CPU only; reads stored embeddings.

With unit vectors u_i (step 4) and the cosine distance D_ij = 1 - u_i . u_j, the motif-distance score of structure i is
    s_i = min_{m in M, m != i} D_im / D_ref,    D_ref = median_{m in M} min_{m' in M, m' != m} D_mm',
where M holds the six canonical motifs other than the triangulated one (s = 1 marks the motifs' own spacing). Per design,
twin and motif: s, its percentile among the 240 random structures, the nearest motif, the nearest random structure, and
the vote of the 7 nearest neighbors among random structures and motifs. Binarization twins must lie close to their parents. Mantel tests (Spearman
correlation of the upper triangles, 999 permutations, numpy default_rng(0)) compare DINOv2, CLIP and the morphometric
distances (step 3 space) over the 261 structures other than the twins.

Inputs:  embeddings (default data/morphology/embeddings.npz, the stored embeddings of the paper; or results/embeddings.npz
         from step 4), results/library.csv, results/descriptors.csv (step 2).
Outputs: results/motif_distance_table.csv, results/motif_distance_summary.json.

usage: python analysis/morphology/05_motif_distance.py [--embeddings FILE]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import study


def mantel(A, B, perms=999, seed=0):
    iu = np.triu_indices(A.shape[0], 1); r0 = spearmanr(A[iu], B[iu]).correlation
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(perms):
        p = rng.permutation(A.shape[0]); r = spearmanr(A[iu], B[p][:, p][iu]).correlation; cnt += r >= r0
    return float(r0), float((cnt + 1) / (perms + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    ap.add_argument("--embeddings", type=Path, default=study.DATA / "embeddings.npz")
    a = ap.parse_args()
    meta = study.read_meta(a.results); ids = [m["id"] for m in meta]
    z = np.load(a.embeddings); assert list(z["ids"]) == ids, "embeddings and library disagree"
    E = {"dino": z["dino"], "clip": z["clip"]}
    grp = np.array([m["group"] for m in meta]); fam = np.array([m["family"] for m in meta]); name = {m["id"]: m["name"] for m in meta}
    bio = [ids.index(b) for b in study.SCORE_MOTIFS]; rnd = np.nonzero(grp == "random")[0]
    ref_set = list(rnd) + [i for i in range(len(ids)) if grp[i] == "motif"]
    out_rows, summ = {}, {}
    for inst, X in E.items():
        D = 1 - X @ X.T
        ref = float(np.median([min(D[i, j] for j in bio if j != i) for i in bio]))
        score = np.array([min(D[i, j] for j in bio if j != i) / ref for i in range(len(ids))])
        nn_bio = [ids[min([j for j in bio if j != i], key=lambda j: D[i, j])] for i in range(len(ids))]
        rnd_scores = score[rnd]
        summ[inst] = dict(D_ref=ref, random_median=float(np.median(rnd_scores)), random_p5=float(np.percentile(rnd_scores, 5)),
                          random_p95=float(np.percentile(rnd_scores, 95)),
                          random_by_family={f: [float(np.percentile(score[fam == f], q)) for q in (5, 50, 95)] for f in study.FAMILIES})
        for i in range(len(ids)):
            if grp[i] == "random":
                continue
            nn = sorted([r for r in ref_set if r != i], key=lambda r: D[i, r])[:7]
            votes = {}
            for r in nn:
                k = fam[r] if grp[r] == "random" else "motif:" + name[ids[r]]; votes[k] = votes.get(k, 0) + 1
            row = out_rows.setdefault(ids[i], dict(id=ids[i], name=name[ids[i]], group=grp[i]))
            row.update({f"{inst}_score": round(float(score[i]), 3), f"{inst}_random_pct": round(float((rnd_scores < score[i]).mean() * 100), 1),
                        f"{inst}_nearest_motif": name[nn_bio[i]], f"{inst}_nearest_random": ids[min(rnd, key=lambda r: D[i, r])],
                        f"{inst}_knn7": ", ".join(f"{k} {v}" for k, v in sorted(votes.items(), key=lambda kv: -kv[1]))})
        summ[inst]["twin_distance"] = {p: float(D[ids.index(p), ids.index(t)]) for p, t in study.TWINS}
    # Mantel: embeddings against the morphometric distances (Euclidean in the standardized descriptor space)
    d, Z, _ = study.load_descriptor_space(a.results); assert list(d["id"]) == ids
    Zv = Z.values; DM = np.sqrt(((Zv[:, None] - Zv[None]) ** 2).sum(-1)); DD = 1 - E["dino"] @ E["dino"].T; DC = 1 - E["clip"] @ E["clip"].T
    keep = np.nonzero(grp != "twin")[0]
    k2 = np.ix_(keep, keep)
    summ["mantel"] = {"n_structures": int(len(keep)), "dino_vs_morpho": mantel(DD[k2], DM[k2]), "clip_vs_morpho": mantel(DC[k2], DM[k2]),
                      "dino_vs_clip": mantel(DD[k2], DC[k2])}
    rows = list(out_rows.values())
    with open(a.results / "motif_distance_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summ, open(a.results / "motif_distance_summary.json", "w"), indent=1)
    for r in rows:
        print(f"{r['name']:28s} DINOv2 {r['dino_score']:.2f} (pct {r['dino_random_pct']:5.1f}) knn {r['dino_knn7']:42s} | "
              f"CLIP {r['clip_score']:.2f} (pct {r['clip_random_pct']:5.1f}) knn {r['clip_knn7']}")
    for inst in ("dino", "clip"):
        print(f"{inst}: D_ref {summ[inst]['D_ref']:.3f}; random families median (5-95 %):",
              {f: f"{v[1]:.2f} ({v[0]:.2f}-{v[2]:.2f})" for f, v in summ[inst]["random_by_family"].items()})
        print(f"{inst}: twin distances", {k: round(v, 4) for k, v in summ[inst]["twin_distance"].items()})
    print("Mantel (r, p):", {k: v for k, v in summ["mantel"].items()})


if __name__ == "__main__":
    main()
