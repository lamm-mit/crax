"""Readers and checks of the morphology study (analysis/morphology), shared by the motif panels (fig5_motifs.py:
main-text Fig. 5a-c, SI Fig. S17) and by si_fig18_structure_library.py and si_fig19_joint_space.py.

Nothing is re-embedded, re-rated or re-simulated: the stored library, descriptors, embeddings, rater answers and
vision-language answers are read, the scores the figures plot are recomputed from them and checked against the study's
tables (motif_distance_table.csv, motif_distance_summary.json, descriptor_fingerprints.csv, rater_summary.json).
Every number a figure quotes is collected in CLAIMS.
"""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

import style as st

RES = st.MORPH                                          # analysis/morphology/results
RULE, INK = st.RULE, st.TEXT

# random-structure families; their own palette, chosen far from every design colour (filled vs open separates the
# two members of a morphological class)
FAMS = ["lloyd_voronoi", "bimodal_foam", "jittered_running_bond", "labyrinth", "stretched_labyrinth", "strut_network"]
FAM_NAME = {"lloyd_voronoi": "random Voronoi foams", "bimodal_foam": "random bimodal foams",
            "jittered_running_bond": "jittered running bond", "labyrinth": "random labyrinths",
            "stretched_labyrinth": "stretched labyrinths", "strut_network": "random strut networks"}
FAM_COL = {"lloyd_voronoi": "#2bb078", "bimodal_foam": "#2bb078", "jittered_running_bond": "#ec88c2",
           "labyrinth": "#29b9d5", "stretched_labyrinth": "#29b9d5", "strut_network": "#ae8fff"}
FAM_OPEN = {"lloyd_voronoi": True, "bimodal_foam": False, "jittered_running_bond": False, "labyrinth": False,
            "stretched_labyrinth": True, "strut_network": False}
TRIO = ["crax_womega", "crax_wu", "crax_wu_lv"]          # the main-text designs
MOTIFS = ["running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam", "glass_sponge", "hierarchical"]
BIO_COLS = [("closed-cell foam (cork)", "closed-cell foam"), ("nacre", "nacre"), ("trabecular bone", "trab. bone"),
            ("honeycomb", "honeycomb"), ("cuttlebone", "cuttlebone"), ("diatom frustule", "diatom"),
            ("glass sponge", "glass sponge"), ("wood", "wood"), ("none", "none")]
ORIG_COLS = [("classical engineered lattice", "lattice"), ("biological or natural", "natural"),
             ("computer-optimized design", "optimized"), ("random computer-generated pattern", "random")]
CLAIMS = []


def claim(cid, text, value, source, check="recomputed"):
    CLAIMS.append(dict(id=cid, claim=text, value=value, source=source, check=check))


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def pct_below(v, ref):
    return float((np.asarray(ref) < v).mean() * 100)


def load():
    """library metadata, ids, stored DINOv2 / CLIP embeddings, descriptors, cell images"""
    meta = read_csv(RES / "library.csv")
    ids = [m["id"] for m in meta]
    z = np.load(st.DATA / "morphology" / "embeddings.npz")
    assert list(z["ids"]) == ids
    desc = read_csv(RES / "descriptors.csv")
    assert [d["id"] for d in desc] == ids
    lib = np.load(RES / "library.npz")
    return meta, ids, {"dino": z["dino"], "clip": z["clip"]}, desc, lib


def embedding_numbers(meta, ids, E):
    """motif-distance score with the random controls, kNN-7 and nearest random structure of every structure,
    checked against motif_distance_table.csv / motif_distance_summary.json"""
    grp = np.array([m["group"] for m in meta])
    fam = np.array([m["family"] for m in meta])
    name = {m["id"]: m["name"] for m in meta}
    bio = [ids.index(b) for b in MOTIFS]
    rnd = np.nonzero(grp == "random")[0]
    ref_set = list(rnd) + [i for i in range(len(ids)) if grp[i] == "motif"]
    table = {r["id"]: r for r in read_csv(RES / "motif_distance_table.csv")}
    summ = json.loads((RES / "motif_distance_summary.json").read_text())
    res = {}
    for inst, X in E.items():
        D = 1 - X @ X.T
        ref = float(np.median([min(D[i, j] for j in bio if j != i) for i in bio]))
        score = np.array([min(D[i, j] for j in bio if j != i) / ref for i in range(len(ids))])
        knn = {}
        for i in range(len(ids)):
            if grp[i] == "random":
                continue
            nn = sorted([r for r in ref_set if r != i], key=lambda r: D[i, r])[:7]
            knn[ids[i]] = Counter(fam[r] if grp[r] == "random" else "motif:" + name[ids[r]] for r in nn)
        nearest = {i: ids[min(rnd, key=lambda r: D[ids.index(i), r])] for i in TRIO}
        res[inst] = dict(D=D, score=score, ref=ref, knn=knn, nearest_random=nearest, random_scores=score[rnd],
                         fam_med={f: float(np.median(score[fam == f])) for f in FAMS})
        assert abs(ref - summ[inst]["D_ref"]) < 1e-6
        for i in TRIO + ["crax_womega_certification_steps", "crax_wu_certification_steps"]:
            k = ids.index(i)
            assert abs(score[k] - float(table[i][f"{inst}_score"])) < 6e-4, (inst, i)
            assert abs(pct_below(score[k], score[rnd]) - float(table[i][f"{inst}_random_pct"])) < 0.06, (inst, i)
    src = "data/morphology/embeddings.npz (recomputed) = motif_distance_table.csv / motif_distance_summary.json"
    d, c = res["dino"], res["clip"]
    for i in TRIO:
        k = ids.index(i)
        nm = st.label(i)
        claim(f"emb_{nm}", f"{nm} DINOv2 motif-distance score; random percentile; kNN-7 (DINOv2)",
              f"{d['score'][k]:.2f}; {pct_below(d['score'][k], d['random_scores']):.1f}th pct; "
              + ", ".join(f"{a} {b}" for a, b in d["knn"][i].most_common()), src)
        claim(f"clip_{nm}", f"{nm} CLIP image-tower score; random percentile; kNN-7 (CLIP)",
              f"{c['score'][k]:.2f}; {pct_below(c['score'][k], c['random_scores']):.1f}th pct; "
              + ", ".join(f"{a} {b}" for a, b in c["knn"][i].most_common()), src)
        claim(f"nn_{nm}", f"{nm} nearest random structure (DINOv2 cosine)",
              f"{d['nearest_random'][i]} (d = {d['D'][k, ids.index(d['nearest_random'][i])]:.3f})", src)
    claim("emb_random_medians", "DINOv2 random-family median scores",
          "; ".join(f"{FAM_NAME[f]} {v:.2f}" for f, v in d["fam_med"].items()), src)
    claim("emb_random_overall", "DINOv2 median / 5-95 % of all 240 random structures",
          f"{np.median(d['random_scores']):.2f} / {np.percentile(d['random_scores'], 5):.2f}-"
          f"{np.percentile(d['random_scores'], 95):.2f}", src)
    return res


def morpho_numbers(meta, ids, desc):
    """descriptor columns the figures plot; strut-thickness fingerprint checked against descriptor_fingerprints.csv"""
    g = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in desc])
    fam = np.array([m["family"] for m in meta])
    mt = {r["id"]: r for r in read_csv(RES / "descriptor_classes.csv")}
    fp = {(r["id"], r["descriptor"]): r for r in read_csv(RES / "descriptor_fingerprints.csv")}
    crax = [m["id"] for m in meta if m["group"] == "design" and m["sub"] == "CRAX"]
    cols = dict(closed=1 - g("void_percolating_frac"), z=g("z_mean"), z3=g("z3_frac"), lewis=g("lewis_r"),
                porecv=g("pore_d_cv"), mu2=g("mu2"), strut=g("strut_t_cv"), da=g("fabric_DA"))
    out = []
    for i in crax:
        k = ids.index(i)
        fmaj = mt[i]["knn7"].split(",")[0].rsplit(" ", 1)[0]
        ref = cols["strut"][fam == fmaj]
        ref = ref[~np.isnan(ref)]
        pct = float((ref < cols["strut"][k]).mean() * 100 + 0.5 * (ref == cols["strut"][k]).mean() * 100)
        row = fp[(i, "strut_t_cv")]
        assert row["family"] == fmaj and abs(pct - float(row["percentile"])) < 0.6, (i, pct, row["percentile"])
        out.append((mt[i]["name"], fmaj, cols["strut"][k], pct))
    claim("fingerprint_all", "strut-thickness CV above the 95th percentile of the design's kNN-7 family",
          f"{sum(p > 95 for *_, p in out)} of {len(out)} CRAX designs; "
          + "; ".join(f"{n} {v:.2f} ({p:.1f}th of {f})" for n, f, v, p in out),
          "descriptors.csv (recomputed) = descriptor_fingerprints.csv")
    return cols


def rater_numbers():
    """blind-rater answers grouped by structure id; Fleiss kappa checked against rater_summary.json"""
    L = read_csv(RES / "rater_answers.csv")
    summ = json.loads((RES / "rater_summary.json").read_text())
    by = defaultdict(list)
    for r in L:
        by[r["item"]].append(r)

    def fleiss(items, key, cats):
        T = np.array([[sum(r[key] == c for r in by[it]) for c in cats] for it in items], float)
        n = T.sum(1)[0]
        Pm = ((T * (T - 1)).sum(1) / (n * (n - 1))).mean()
        pj = T.sum(0) / T.sum()
        return (Pm - (pj ** 2).sum()) / (1 - (pj ** 2).sum())
    items = sorted(by)
    kb = fleiss(items, "bio", sorted({r["bio"] for r in L}))
    ko = fleiss(items, "origin", sorted({r["origin"] for r in L}))
    assert abs(kb - summ["fleiss_kappa_bio"]) < 1e-6 and abs(ko - summ["fleiss_kappa_origin"]) < 1e-6
    claim("kappa", "Fleiss kappa, biological match / origin (3 raters x 36 images)", f"{kb:.2f} / {ko:.2f}",
          "rater_answers.csv (recomputed)")
    return L, by


def vlm_rows():
    """Qwen2-VL-7B forced-choice answers (majority of three option orders) mapped onto the raters' vocabulary"""
    T = read_csv(RES / "vlm_table.csv")
    bio_of = lambda s: next(v for v, _ in BIO_COLS if s.startswith(v.split(" (")[0]) or
                            (v == "none" and s.startswith("none")))
    orig = {"a classical engineered lattice": "classical engineered lattice",
            "a biological or natural structure": "biological or natural",
            "a computer-optimized design": "computer-optimized design",
            "a random computer-generated pattern": "random computer-generated pattern"}
    return [dict(bio=bio_of(r["biomatch"]), origin=orig[r["prov"]], group=r["group"], family=r["family"], id=r["id"],
                 natural=r["vlm_natural"]) for r in T]


def joint_space():
    """the stored joint image-text result (provenance/single_rater_naming), own-description count checked"""
    d = st.MORPH_PROVENANCE / "single_rater_naming"
    J = json.loads((d / "joint_space_original.json").read_text())
    owner = defaultdict(set)
    for t in J["texts"]:
        if t["owner"]:
            owner[t["phrase"]].add(t["owner"])
    own = [im["id"] in owner.get(im["nearest_phrase"], set()) for im in J["images"]]
    assert sum(own) == J["own_nearest"], (sum(own), J["own_nearest"])
    desc = json.loads((d / "descriptions_reconstructed.json").read_text())["descriptions"]
    return J, owner, desc
