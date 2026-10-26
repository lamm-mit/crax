#!/usr/bin/env python3
"""Check the numbers that the paper quotes from the morphology study against the tables in results/.

Run after steps 1-3 and 5-7 (step 4 and step 8 are optional). Prints one line per claim and exits with status 1 if any
claim fails. Values are compared at the precision printed in the paper.

usage: python analysis/morphology/check_paper_numbers.py
"""
import csv
import json
import sys

import study

R = study.RESULTS
FAILS = []


def check(label, got, want):
    ok = got == want
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {got}" + ("" if ok else f" (paper: {want})"))
    if not ok:
        FAILS.append(label)


def rows(name):
    with open(R / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f2(x):
    return f"{float(x):.2f}"


def pct(x):
    return f"{float(x):.0f}"


def main():
    meta = {m["id"]: m for m in rows("library.csv")}
    crax = [i for i, m in meta.items() if m["sub"] == "CRAX"]
    phi = lambda ids: f"{min(float(meta[i]['phi']) for i in ids):.3f}-{max(float(meta[i]['phi']) for i in ids):.3f}"
    print("Structures (SI Structures)")
    check("CRAX designs: number, solid fraction", (len(crax), phi(crax)), (12, "0.345-0.366"))
    check("random structures: solid fraction", phi([i for i, m in meta.items() if m["group"] == "random"]), "0.350-0.350")
    check("designs and motifs: solid fraction", phi([i for i, m in meta.items() if m["group"] in ("design", "motif")]), "0.345-0.384")

    print("Morphometric descriptors (SI Morphometric descriptors, descriptor-values table; main text)")
    d = {r["id"]: r for r in rows("descriptors.csv")}
    check("regular lattices: mu2, <n>", [(i, f2(d[i]["mu2"]), f"{float(d[i]['n_mean']):.0f}") for i in
                                         ("running_bond", "squashed_honeycomb", "regular_hexagon", "hierarchical", "triangulated")],
          [("running_bond", "0.00", "6"), ("squashed_honeycomb", "0.00", "6"), ("regular_hexagon", "0.00", "6"),
           ("hierarchical", "0.00", "4"), ("triangulated", "0.00", "3")])
    check("Voronoi motif mu2", f"{float(d['voronoi_foam']['mu2']):.1f}", "1.6")
    cls = {r["id"]: r for r in rows("descriptor_classes.csv")}
    check("kNN-7 class of the main-text designs", [cls[i]["knn7"].split(", ")[0] for i in study.MAIN_TEXT],
          ["bimodal_foam 7", "bimodal_foam 6", "lloyd_voronoi 3"])
    tab = {r["descriptor"]: r for r in rows("descriptor_values_table.csv")}
    t = tab["pore_d_cv"]
    check("CRAX-WΩ pore polydispersity, P_BF, P_VF", (f2(t["crax_womega_value"]), t["crax_womega_P_BF"], t["crax_womega_P_VF"]), ("0.75", "82.5", "100.0"))
    t = tab["mu2"]
    check("CRAX-WΩ mu2, P_BF", (f"{float(t['crax_womega_value']):.1f}", t["crax_womega_P_BF"]), ("6.8", "95.0"))
    t = tab["strut_t_cv"]
    check("strut-thickness CV of the main-text designs", [f2(t[f"{i}_value"]) for i in study.MAIN_TEXT], ["0.28", "0.35", "0.27"])
    check("  percentile in the majority family (BF, BF, VF)", (t["crax_womega_P_BF"], t["crax_wu_P_BF"], t["crax_wu_lv_P_VF"]), ("100.0", "100.0", "97.5"))
    check("  random bimodal foams, 5-95 %", (f2(t["BF_p5"]), f2(t["BF_p95"])), ("0.06", "0.20"))
    check("CRAX-WU-LV interface fabric anisotropy", f"{float(tab['fabric_DA']['crax_wu_lv_value']):.1f}", "2.8")
    check("main-text designs: junction degree range", f"{min(float(d[i]['z_mean']) for i in study.MAIN_TEXT):.2f}-"
          f"{max(float(d[i]['z_mean']) for i in study.MAIN_TEXT):.2f}", "2.91-3.03")
    check("main-text designs: Lewis-law r range", f"{min(float(d[i]['lewis_r']) for i in study.MAIN_TEXT):.2f}-"
          f"{max(float(d[i]['lewis_r']) for i in study.MAIN_TEXT):.2f}", "0.66-0.95")
    check("main-text designs: closed-cell (percolating-void share)", [f2(d[i]["void_percolating_frac"]) for i in study.MAIN_TEXT], ["0.00"] * 3)
    fp = [r for r in rows("descriptor_fingerprints.csv") if r["descriptor"] == "strut_t_cv"]
    above = [r for r in fp if float(r["percentile"]) > 95]
    check("CRAX designs with strut-thickness CV above the 95th percentile", (len(above), len([r for r in fp if r["id"] in crax])), (9, 12))
    check("  exceptions", sorted((r["id"], r["family"], r["percentile"]) for r in fp if r["id"] in crax and float(r["percentile"]) <= 95),
          sorted([("crax_mwomega", "strut_network", "40.0"), ("crax_mpomega_0p6", "lloyd_voronoi", "95.0"),
                  ("crax_mwomega_0p6", "strut_network", "87.5")]))

    print("Image embeddings (SI Image embeddings, motif-distance table; main text)")
    s = json.load(open(R / "motif_distance_summary.json"))
    check("D_ref DINOv2, CLIP", (f"{s['dino']['D_ref']:.3f}", f"{s['clip']['D_ref']:.3f}"), ("0.159", "0.147"))
    e = {r["id"]: r for r in rows("motif_distance_table.csv")}
    short = {"bimodal_foam": "bimodal", "lloyd_voronoi": "Voronoi", "strut_network": "strut net.", "labyrinth": "labyrinth",
             "jittered_running_bond": "brick", "stretched_labyrinth": "stretched"}

    def emb(i, inst):
        lab, n = e[i][f"{inst}_knn7"].split(", ")[0].rsplit(" ", 1)
        return (f2(e[i][f"{inst}_score"]), pct(e[i][f"{inst}_random_pct"]), f"{short[lab]} {n}/7")
    paper = {"crax_womega": (("0.90", "35", "bimodal 7/7"), ("0.44", "14", "bimodal 7/7")),
             "crax_wu": (("0.78", "22", "bimodal 6/7"), ("0.43", "13", "bimodal 4/7")),
             "crax_wu_lv": (("1.74", "52", "Voronoi 5/7"), ("0.70", "41", "labyrinth 6/7")),
             "crax_womega_certification_steps": (("0.60", "5", "bimodal 6/7"), ("0.42", "12", "bimodal 4/7")),
             "crax_wu_certification_steps": (("1.26", "49", "bimodal 5/7"), ("0.48", "18", "bimodal 3/7")),
             "crax_mwomega": (("1.56", "50", "bimodal 3/7"), ("0.58", "30", "strut net. 3/7")),
             "crax_mpomega": (("0.80", "25", "bimodal 4/7"), ("0.40", "11", "strut net. 5/7")),
             "crax_mwomega_0p6": (("1.78", "52", "strut net. 4/7"), ("0.84", "60", "strut net. 6/7")),
             "crax_mpomega_0p6": (("1.11", "46", "Voronoi 4/7"), ("0.34", "5", "bimodal 4/7")),
             "warm_start_beta16": (("1.17", "47", "bimodal 7/7"), ("0.45", "14", "bimodal 7/7")),
             "warm_start_beta8": (("1.21", "48", "bimodal 7/7"), ("0.47", "16", "bimodal 6/7")),
             "warm_start_beta4": (("1.25", "49", "bimodal 6/7"), ("0.47", "16", "bimodal 4/7")),
             "simp_komega": (("1.23", "49", "Voronoi 4/7"), ("1.14", "96", "Voronoi 3/7")),
             "simp_ku": (("1.88", "53", "brick 6/7"), ("1.67", "100", "labyrinth 4/7"))}
    for i, want in paper.items():
        check(f"  {meta[i]['name']}: (s, pct, nearest neighbors) DINOv2, CLIP", (emb(i, "dino"), emb(i, "clip")), want)
    check("main-text designs: family of the nearest random structure (DINOv2)",
          [e[i]["dino_nearest_random"].rsplit("_", 1)[0] for i in study.MAIN_TEXT], ["bimodal_foam", "bimodal_foam", "lloyd_voronoi"])
    fam_paper = {"lloyd_voronoi": ("0.75 (0.41-1.07)", "0.45 (0.30-0.71)"), "bimodal_foam": ("0.82 (0.61-1.22)", "0.52 (0.31-0.79)"),
                 "jittered_running_bond": ("0.85 (0.57-1.15)", "0.84 (0.56-0.97)"), "labyrinth": ("2.53 (1.82-3.11)", "0.81 (0.54-1.07)"),
                 "stretched_labyrinth": ("2.90 (2.41-3.34)", "0.97 (0.83-1.06)"), "strut_network": ("2.39 (1.71-3.01)", "0.83 (0.47-1.38)")}
    for f, want in fam_paper.items():
        got = tuple(f"{v[1]:.2f} ({v[0]:.2f}-{v[2]:.2f})" for v in (s["dino"]["random_by_family"][f], s["clip"]["random_by_family"][f]))
        check(f"  random {f}: median (5-95 %) DINOv2, CLIP", got, want)
    check("twins: largest distance to parent, DINOv2, CLIP", (f"{max(s['dino']['twin_distance'].values()):.4f}",
                                                                f"{max(s['clip']['twin_distance'].values()):.4f}"), ("0.0058", "0.0017"))
    m = s["mantel"]
    check("Mantel: n, r (DINOv2-morpho, CLIP-morpho, DINOv2-CLIP), max p",
          (m["n_structures"], f2(m["dino_vs_morpho"][0]), f2(m["clip_vs_morpho"][0]), f2(m["dino_vs_clip"][0]),
           max(m[k][1] for k in ("dino_vs_morpho", "clip_vs_morpho", "dino_vs_clip")) <= 0.001), (261, "0.54", "0.55", "0.74", True))

    print("Blind raters (SI Blind raters, rater table; main text)")
    r = json.load(open(R / "rater_summary.json"))
    check("Fleiss kappa: biological match, origin", (f2(r["fleiss_kappa_bio"]), f2(r["fleiss_kappa_origin"])), ("0.70", "0.61"))
    A = rows("rater_answers.csv")
    cnt = lambda sel, test: (sum(1 for x in A if sel(x) and test(x)), sum(1 for x in A if sel(x)))
    cork = lambda x: x["bio"] == "closed-cell foam (cork)"
    check("CRAX-WΩ and its re-optimized version: closed-cell foam (cork)", cnt(lambda x: x["item"] in ("crax_womega", "crax_womega_certification_steps"), cork), (6, 6))
    check("random bimodal foams: closed-cell foam (cork)", cnt(lambda x: x["family"] == "bimodal_foam", cork), (10, 12))
    check("CRAX-WU-LV: nacre", cnt(lambda x: x["item"] == "crax_wu_lv", lambda x: x["bio"] == "nacre"), (3, 3))
    check("jittered running bond: nacre", cnt(lambda x: x["family"] == "jittered_running_bond", lambda x: x["bio"] == "nacre"), (9, 9))
    cuttle = sorted({x["item"] for x in A if x["bio"] == "cuttlebone" and x["pop"] in ("CRAX", "random")})
    check("structures labeled cuttlebone (CRAX and random)", cuttle, ["crax_wu_certification_steps"])
    five = ["crax_womega", "crax_wu", "crax_wu_lv", "crax_womega_certification_steps", "crax_wu_certification_steps"]
    opt = lambda x: x["origin"] == "computer-optimized design"
    nat = lambda x: x["origin"] == "biological or natural"
    check("five production-material designs: computer-optimized", cnt(lambda x: x["item"] in five, opt), (0, 15))
    check("two designs at l_ch/L = 0.10: computer-optimized", cnt(lambda x: x["item"] in ("crax_mwomega", "crax_mpomega_0p6"), opt), (6, 6))
    check("five production-material designs: natural", cnt(lambda x: x["item"] in five, nat), (8, 15))
    foams_lab = ("lloyd_voronoi", "bimodal_foam", "labyrinth")
    check("random foams and labyrinths: natural", cnt(lambda x: x["family"] in foams_lab, nat), (5, 33))
    check("  with the stretched labyrinths", cnt(lambda x: x["family"] in foams_lab + ("stretched_labyrinth",), nat), (6, 42))
    per_rater = {k: sorted({x["origin"] for x in A if x["item"] in five and x["rater"] == k}) for k in ("1", "2", "3")}
    check("one rater all five random, another all five natural",
          sorted(v[0] for v in per_rater.values() if len(v) == 1), ["biological or natural", "random computer-generated pattern"])

    print("Vision-language naming study (SI; main text)")
    v = json.load(open(R / "vlm_summary.json"))
    for k, want in (("n_images", 69), ("biomatch_all_three_orders_agree", [50, 69]), ("spongy_bone_bimodal_foams", [6, 8]),
                    ("spongy_bone_crax", [6, 12]), ("cuttlebone_labyrinths", [16, 16]), ("nacre_jittered_running_bond", [8, 8]),
                    ("computer_optimized_crax", [9, 12]), ("computer_optimized_random", [31, 48]), ("computer_optimized_motifs", [2, 7]),
                    ("gives_up_name_crax", [8, 12]), ("gives_up_name_random", [29, 48])):
        check(k, v[k], want)

    print("Joint image-text space (SI; stored result of the original run)")
    j = json.load(open(study.PROVENANCE / "single_rater_naming" / "joint_space_original.json", encoding="utf-8"))
    check("images nearest their own description (stored result)", j["own_nearest"], 7)
    if (R / "joint_space.json").exists():
        jr = json.load(open(R / "joint_space.json", encoding="utf-8"))
        same = sum(a["nearest_phrase"] == b["nearest_phrase"] for a, b in zip(jr["images"], j["images"]))
        print(f"[info] re-run (step 8): nearest phrase as stored for {same} of 12 images; own-nearest {jr['own_nearest']}")

    print(f"\n{len(FAILS)} claim(s) failed" + (": " + "; ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
