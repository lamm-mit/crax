#!/usr/bin/env python3
"""Step 7: the vision-language naming study (SI "Vision-language naming study"; main-text Fig. 5d).

The open-weight model Qwen2-VL-7B-Instruct (bfloat16, greedy decoding, run locally) named 69 images: the 14 designs, the
seven motifs and the first eight random structures of each family, each 224 px render upsampled to 448 px. After the
preamble PRE it answered four questions:
  name        a free name of 2-5 words
  natural     the most similar natural material or biological structure (at most six words)
  biomatch    forced choice among eight load-bearing biological structures and "none of these"
  provenance  forced choice among four origins
Each forced choice was posed in three option orders (random.Random(20261003)) and the majority answer kept.

  run        (GPU, ~16 GB; needs torch and transformers) asks the model and writes results/vlm_answers.json
  tabulate   (default, CPU) majority answers per image from an answers file (default data/morphology/vlm_answers.json,
             the stored answers of the paper) -> results/vlm_table.csv, and the counts quoted in the paper ->
             results/vlm_summary.json

Three-way ties. When the three option orders give three different answers, the original script kept
max(set(v), key=v.count), i.e. an arbitrary member of the tie (Python set order). The stored answers have seven such
cases (3 biological, 4 origin answers); the paper's counts use the choices of the original run, recorded in
data/morphology/vlm_table.csv, and `tabulate` takes a tie's choice from that file when the image is in it (otherwise it
keeps the original rule and says so). Image ids and the agreement columns flag every tie (agree = 1).

usage: python analysis/morphology/07_vlm_naming.py [run|tabulate] [--answers FILE] [--tie-choices FILE]
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import study

MODEL = "Qwen/Qwen2-VL-7B-Instruct"
PRE = "Respond in English only. This is a binary image of a periodic 2D material microstructure (dark = solid material, white = void). "
BIO = ["honeycomb", "nacre (brick-and-mortar)", "trabecular bone", "closed-cell foam (soap froth, cork)", "cuttlebone (wavy lamellae with pillars)",
       "diatom frustule (perforated shell, pores of two sizes)", "glass sponge (square lattice with diagonal braces)", "wood (aligned elongated cells)", "none of these"]
PROV = ["a classical engineered lattice", "a biological or natural structure", "a computer-optimized design", "a random computer-generated pattern"]
LET = "ABCDEFGHI"


def pick(meta):
    """The 69 images: designs (not the twins) and motifs, then the first eight random structures of each family."""
    sel = [m for m in meta if m["group"] in ("design", "motif")]
    for fam in study.FAMILIES:
        sel += [m for m in meta if m["family"] == fam][:8]
    return sel


def mc_prompt(opts, kind):
    lines = "\n".join(f"{LET[k]}. {o}" for k, o in enumerate(opts))
    if kind == "bio":
        return PRE + "Which ONE of these biological materials does the pattern resemble most?\n" + lines + "\nAnswer with the letter only."
    return PRE + "Is this pattern most likely:\n" + lines + "\nAnswer with the letter only."


def parse_letter(ans, opts):
    m = re.search(r"\b([A-I])\b", ans.strip().upper())
    if m and LET.index(m.group(1)) < len(opts):
        return opts[LET.index(m.group(1))]
    for o in opts:                                                           # model answered with the text instead
        if o.split(" (")[0].lower() in ans.lower():
            return o
    return "unparsed: " + ans[:40]


def option_orders():
    rng = random.Random(study.SEED)
    perms_bio = [rng.sample(BIO[:-1], len(BIO) - 1) + [BIO[-1]] for _ in range(3)]
    perms_prov = [rng.sample(PROV, len(PROV)) for _ in range(3)]
    return perms_bio, perms_prov


def run(results, out):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    sel = pick(study.read_meta(results))
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(MODEL)

    def ask(img, q, n=40):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=n, do_sample=False)
        return proc.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

    perms_bio, perms_prov = option_orders()
    raw = {}
    for k, m in enumerate(sel):
        img = Image.open(results / "renders" / f"{m['id']}.png").convert("RGB").resize((448, 448), Image.LANCZOS)
        a = dict(name=ask(img, PRE + "Give it a short descriptive name, 2-5 words. Answer with the name only."),
                 natural=ask(img, PRE + "Which natural material or biological structure does this pattern most resemble? Answer in at most 6 words."))
        a["biomatch_raw"] = [ask(img, mc_prompt(p, "bio"), 8) for p in perms_bio]; a["biomatch"] = [parse_letter(x, p) for x, p in zip(a["biomatch_raw"], perms_bio)]
        a["prov_raw"] = [ask(img, mc_prompt(p, "prov"), 8) for p in perms_prov]; a["prov"] = [parse_letter(x, p) for x, p in zip(a["prov_raw"], perms_prov)]
        raw[m["id"]] = a
        print(f"{k:2d} {m['name'][:30]:30s} | {a['name'][:32]:32s} | {a['natural'][:30]:30s} | {a['biomatch']} | {a['prov']}", flush=True)
    json.dump(dict(model=MODEL, perms_bio=perms_bio, perms_prov=perms_prov, answers=raw), open(out, "w"), indent=1)
    print("wrote", out)


def tabulate(results, answers, tie_choices):
    meta = study.read_meta(results); sel = pick(meta)
    J = json.load(open(answers)); A = J["answers"]
    assert (J["perms_bio"], J["perms_prov"]) == tuple(option_orders()), "option orders differ from the seeded orders"
    ties = {}
    if tie_choices and Path(tie_choices).exists():
        ties = {r["id"]: r for r in csv.DictReader(open(tie_choices, encoding="utf-8"))}
    rows, notes = [], []
    for m in sel:
        a = A[m["id"]]; row = dict(id=m["id"], name=m["name"], group=m["group"], family=m["family"], vlm_name=a["name"], vlm_natural=a["natural"])
        for field, col in (("biomatch", "biomatch"), ("prov", "prov")):
            v = a[field]; agree = max(v.count(x) for x in v)
            if agree > 1:
                choice = max(set(v), key=v.count)
            elif m["id"] in ties and ties[m["id"]][col] in v:
                choice = ties[m["id"]][col]; notes.append(f"{m['id']} {col}: three-way tie, choice of the original run '{choice}'")
            else:
                choice = max(set(v), key=v.count); notes.append(f"{m['id']} {col}: three-way tie, arbitrary choice '{choice}'")
            row[col] = choice; row[f"{col}_agree"] = agree
        rows.append(row)
    with open(results / "vlm_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # counts quoted in the SI and the main text
    sub = {m["id"]: m["sub"] for m in meta}
    crax = [r for r in rows if sub[r["id"]] == "CRAX"]
    rnd = [r for r in rows if r["group"] == "random"]; mot = [r for r in rows if r["group"] == "motif"]
    fam = lambda f: [r for r in rows if r["family"] == f]
    cnt = lambda rs, test: [sum(1 for r in rs if test(r)), len(rs)]
    comp = lambda r: r["prov"] == "a computer-optimized design"
    giveup = lambda r: "binary" in r["vlm_name"].lower() or "microstructure" in r["vlm_name"].lower()
    S = dict(n_images=len(rows),
             biomatch_all_three_orders_agree=cnt(rows, lambda r: r["biomatch_agree"] == 3),
             spongy_bone_bimodal_foams=cnt(fam("bimodal_foam"), lambda r: "spongy bone" in r["vlm_natural"].lower()),
             spongy_bone_crax=cnt(crax, lambda r: "spongy bone" in r["vlm_natural"].lower()),
             cuttlebone_labyrinths=cnt(fam("labyrinth") + fam("stretched_labyrinth"), lambda r: r["biomatch"].startswith("cuttlebone")),
             nacre_jittered_running_bond=cnt(fam("jittered_running_bond"), lambda r: r["biomatch"].startswith("nacre")),
             computer_optimized_crax=cnt(crax, comp), computer_optimized_random=cnt(rnd, comp), computer_optimized_motifs=cnt(mot, comp),
             gives_up_name_crax=cnt(crax, giveup), gives_up_name_random=cnt(rnd, giveup),
             random_computer_generated_any=cnt(rows, lambda r: "a random computer-generated pattern" in A[r["id"]]["prov"]),
             ties=notes)
    json.dump(S, open(results / "vlm_summary.json", "w"), indent=1, ensure_ascii=False)
    for k, v in S.items():
        print(f"{k}: {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", default="tabulate", choices=["run", "tabulate"])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    ap.add_argument("--answers", type=Path, default=study.DATA / "vlm_answers.json", help="tabulate: answers file")
    ap.add_argument("--tie-choices", type=Path, default=study.DATA / "vlm_table.csv",
                    help="tabulate: table of the original run, whose choices resolve three-way ties")
    a = ap.parse_args()
    if a.step == "run":
        run(a.results, a.results / "vlm_answers.json")
    else:
        tabulate(a.results, a.answers, a.tie_choices)


if __name__ == "__main__":
    main()
