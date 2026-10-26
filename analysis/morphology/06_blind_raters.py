#!/usr/bin/env python3
"""Step 6: the three blind raters (SI "Blind raters", Table "Blind-rater answers for the SIMP baselines and the motifs";
main-text Fig. 5c).

Three independent, context-free large-language-model raters (Claude Fable 5.1 subagents, 3 October 2026) each labeled 36
anonymized 448 px renders: seven CRAX designs, the two SIMP baselines, the seven motifs and 20 random structures. The
prompts, raw answers, the original preparation script and the unblinding key are in provenance/blind_raters/.

  prepare   re-creates the 36 rater images and the key from the library, with the seeds of the study: the 20 random
            structures drawn with random.Random(20261003) from structures 8-39 of each family (four Voronoi foams at Lloyd
            levels 0, 2, 8 and 32, four bimodal foams, three of each other family), rater r's order shuffled with
            random.Random(1000 + r); then checks that the key equals the original key. Writes
            results/rater_images/r{1,2,3}/img_01..36.png and results/rater_key.json.
  analyze   (default) parses the three verbatim answer tables to the fixed answer lists, unblinds them with the original
            key, and computes Fleiss' kappa over the 36 images for the biological match and the origin.
            Writes results/rater_answers.csv (one row per rater x image), results/rater_summary.json and
            results/rater_table.csv (the SI table: SIMP baselines and motifs).

The original key names the structures by the internal labels of the development code; provenance/public_ids.json
translates them to the public identifiers of library.csv.

usage: python analysis/morphology/06_blind_raters.py [prepare|analyze]
"""
import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

import study

BIO = ["honeycomb", "nacre", "trabecular bone", "closed-cell foam (cork)", "cuttlebone", "diatom frustule", "glass sponge", "wood", "none"]
ORIG = ["classical engineered lattice", "biological or natural", "computer-optimized design", "random computer-generated pattern"]
RAW = study.PROVENANCE / "blind_raters"

# the 16 non-random items, in the order of the original preparation script
CRAX_ITEMS = ["crax_womega", "crax_wu", "crax_wu_lv", "crax_womega_certification_steps", "crax_wu_certification_steps", "crax_mwomega", "crax_mpomega_0p6"]
SIMP_ITEMS = ["simp_komega", "simp_ku"]
MOTIF_ITEMS = ["running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam", "glass_sponge", "hierarchical", "triangulated"]
WANT = {"lloyd_voronoi": 4, "bimodal_foam": 4, "labyrinth": 3, "stretched_labyrinth": 3, "jittered_running_bond": 3, "strut_network": 3}


def to_public(label, table=None):
    """Internal label of the original key -> public id (provenance/public_ids.json)."""
    table = table or json.load(open(study.PROVENANCE / "public_ids.json"))
    if label in table["designs"]:
        return table["designs"][label]
    fam, k = label.rsplit("_", 1)
    return f"{table['random_families'][fam]}_{k}"


def original_key():
    """The original unblinding key, translated to public ids: (items, {rater: {img: id}})."""
    table = json.load(open(study.PROVENANCE / "public_ids.json"))
    key = json.load(open(RAW / "unblinding_key.json"))
    items = [to_public(i, table) for i in key["items"]]
    per = {r: {img: to_public(i, table) for img, i in m.items()} for r, m in key["key"].items()}
    return items, per


def prepare(results):
    meta_rows, cells = study.load_library(results)
    meta = {m["id"]: m for m in meta_rows}
    rng = random.Random(study.SEED)
    rnd = []
    for fam, k in WANT.items():
        pool = [i for i, m in meta.items() if m["family"] == fam and int(i.rsplit("_", 1)[1]) >= 8]   # not the 8 shown to the VLM
        if fam == "lloyd_voronoi":                                     # spread over the Lloyd levels
            by = {}
            for i in pool:
                by.setdefault(json.loads(meta[i]["params"])["lloyd"], []).append(i)
            picks = [rng.choice(by[lv]) for lv in (0, 2, 8, 32) if lv in by][:k]
        else:
            picks = rng.sample(pool, k)
        rnd += picks
    items = CRAX_ITEMS + SIMP_ITEMS + MOTIF_ITEMS + rnd
    key = {}
    for r in (1, 2, 3):
        d = results / "rater_images" / f"r{r}"; d.mkdir(parents=True, exist_ok=True)
        order = items[:]; random.Random(1000 + r).shuffle(order)
        key[f"r{r}"] = {}
        for n, i in enumerate(order, start=1):
            study.render(cells[i], 448).save(d / f"img_{n:02d}.png"); key[f"r{r}"][f"img_{n:02d}"] = i
    json.dump(dict(items=items, key=key), open(results / "rater_key.json", "w"), indent=1)
    o_items, o_key = original_key()
    same = items == o_items and key == o_key
    print(f"{len(items)} images per rater written to {results / 'rater_images'}; identical to the original key: {same}")
    return same


def norm(v, opts):
    v = v.strip().lower().replace("*", "")
    for o in opts:
        if v == o or v.startswith(o.split(" (")[0]):
            return o
    return "UNPARSED:" + v


def parse(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip().startswith("|"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 6 or not re.match(r"(img_)?\d+", c[0].lower()):
            continue
        n = int(re.findall(r"\d+", c[0])[0])
        rows.append(dict(img=f"img_{n:02d}", name=c[1], bio=norm(c[2], BIO), origin=norm(c[3], ORIG),
                         conf=int(re.findall(r"\d", c[4])[0]) if re.findall(r"\d", c[4]) else None, cue=c[5]))
    return rows


def fleiss(table):
    """Fleiss' kappa; table: items x categories counts (each row sums to the number of raters)."""
    T = np.asarray(table, float); n = T.sum(1)[0]; N = T.shape[0]
    p = T.sum(0) / (N * n); P = ((T * (T - 1)).sum(1)) / (n * (n - 1)); Pb, Pe = P.mean(), (p ** 2).sum()
    return float((Pb - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def population(m):
    if m["sub"] in ("CRAX", "SIMP"):
        return m["sub"]
    return "motif" if m["group"] == "motif" else "random"


def analyze(results):
    meta = {m["id"]: m for m in study.read_meta(results)}
    items, key = original_key()
    long = []
    for r in (1, 2, 3):
        rows = parse(RAW / f"rater{r}_answer.md"); assert len(rows) == 36, (r, len(rows))
        for x in rows:
            i = key[f"r{r}"][x["img"]]; m = meta[i]
            long.append(dict(rater=r, item=i, structure=m["name"], pop=population(m), family=m["family"],
                             **{k: x[k] for k in ("img", "name", "bio", "origin", "conf", "cue")}))
    unparsed = [x for x in long if x["bio"].startswith("UNPARSED") or x["origin"].startswith("UNPARSED")]
    assert not unparsed, unparsed
    with open(results / "rater_answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long[0])); w.writeheader(); w.writerows(long)
    S = {}
    for field, opts in (("bio", BIO), ("origin", ORIG)):
        tab = [[sum(1 for x in long if x["item"] == i and x[field] == o) for o in opts] for i in items]
        S[f"fleiss_kappa_{field}"] = fleiss(tab)
    pops = ["CRAX", "SIMP", "motif", "random"]
    for field in ("bio", "origin"):
        S[f"{field}_by_pop"] = {p: dict(collections.Counter(x[field] for x in long if x["pop"] == p)) for p in pops}
        S[f"{field}_by_family"] = {f: dict(collections.Counter(x[field] for x in long if x["family"] == f)) for f in study.FAMILIES}
    share = lambda p, o: sum(x["origin"] == o for x in long if x["pop"] == p) / max(1, sum(x["pop"] == p for x in long))
    S["share_computer_optimized"] = {p: share(p, "computer-optimized design") for p in pops}
    S["share_random"] = {p: share(p, "random computer-generated pattern") for p in pops}
    S["per_structure"] = {}
    for i in items:
        xs = [x for x in long if x["item"] == i]
        S["per_structure"][i] = dict(name=meta[i]["name"], pop=xs[0]["pop"], family=xs[0]["family"], names=[x["name"] for x in xs],
                                     bio=[x["bio"] for x in xs], origin=[x["origin"] for x in xs], conf=[x["conf"] for x in xs])
    json.dump(S, open(results / "rater_summary.json", "w"), indent=1, ensure_ascii=False)
    short = {"classical engineered lattice": "lattice", "computer-optimized design": "optimized",
             "random computer-generated pattern": "random", "biological or natural": "natural"}
    with open(results / "rater_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "structure", "free_names", "closest_biological_structure", "origin"])
        for i in SIMP_ITEMS + MOTIF_ITEMS:
            v = S["per_structure"][i]
            w.writerow([i, v["name"], " / ".join(v["names"]), ", ".join(v["bio"]), ", ".join(short[o] for o in v["origin"])])
    print(f"Fleiss kappa: biological match {S['fleiss_kappa_bio']:.3f}, origin {S['fleiss_kappa_origin']:.3f} "
          f"({len(items)} images, {len(long)} answers)")
    for i, v in S["per_structure"].items():
        if v["pop"] != "random":
            print(f"{v['name']:24s} | {' / '.join(v['names'])} | {', '.join(v['bio'])} | {', '.join(o.split(' ')[0] for o in v['origin'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", default="analyze", choices=["prepare", "analyze"])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    a = ap.parse_args()
    prepare(a.results) if a.step == "prepare" else analyze(a.results)


if __name__ == "__main__":
    main()
