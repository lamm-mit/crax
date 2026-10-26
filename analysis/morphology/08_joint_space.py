#!/usr/bin/env python3
"""Step 8 (optional, needs PyTorch): the joint image-text space of the single-rater naming round (SI "Joint image-text
space", SI figure "Joint image-text space"). Not used by main-text Fig. 5.

Twelve structures (the three main-text designs, the two SIMP baselines and the seven motifs) were described by one
context-free rater on 26 August 2026 (provenance/single_rater_naming/). The CLIP ViT-B/32 text tower embeds, per structure,
the motif phrase and the first clause of the biological analogue (24 phrases), plus 13 anchor words (seven cellular-solid
classes and six structural-biology terms); the image tower embeds one 224 px render per structure (LAION-2B weights, no
dihedral averaging). The modality gap is removed by centering each modality and renormalizing; the phrase nearest each
image is then found by cosine similarity in the full 512 dimensions.

The renders shown to CLIP in August were lost; they followed the 224 px convention of study.render(), which this script
uses (results/renders/ from step 1). The stored result of the original run, provenance/single_rater_naming/
joint_space_original.json, keeps the nearest phrase of every image; --compare checks a re-run against it. (The original
run also computed a 3D metric-MDS layout for an interactive view; no paper figure uses it, so it is not repeated here.)

Requires: torch, open_clip_torch, Pillow. Weights are downloaded by open_clip on first use (about 0.6 GB).
Inputs:  provenance/single_rater_naming/descriptions_reconstructed.json, results/renders/.
Output:  results/joint_space.json (nearest phrase per image, own-description count, full image x phrase similarity matrix).

usage: python analysis/morphology/08_joint_space.py [--compare provenance/single_rater_naming/joint_space_original.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import study

# image order of the original run (it fixes the phrase order)
ORDER = ["regular_hexagon", "squashed_honeycomb", "running_bond", "voronoi_foam", "glass_sponge", "triangulated", "hierarchical",
         "simp_ku", "simp_komega", "crax_wu_lv", "crax_wu", "crax_womega"]
ANCH_CLASS = ["regular honeycomb", "closed-cell foam", "open-cell foam", "laminate", "brick-and-mortar composite", "truss lattice",
              "stochastic foam"]
ANCH_BIO = ["nacre", "trabecular bone", "cuttlebone", "diatom frustule", "glass-sponge skeleton", "plant parenchyma"]
SRC = study.PROVENANCE / "single_rater_naming"


def renorm(A):
    """Remove the modality gap: center, then renormalize to unit length."""
    A = A - A.mean(0)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    ap.add_argument("--compare", type=Path, help="stored result of the original run")
    a = ap.parse_args()
    import open_clip
    import torch
    from PIL import Image
    torch.set_grad_enabled(False)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tok = open_clip.get_tokenizer("ViT-B-32"); model.eval()
    desc = json.load(open(SRC / "descriptions_reconstructed.json", encoding="utf-8"))["descriptions"]
    names = {m["id"]: m["name"] for m in study.read_meta(a.results)}

    IV = []
    for i in ORDER:
        img = preprocess(Image.open(a.results / "renders" / f"{i}.png").convert("RGB")).unsqueeze(0)
        IV.append(torch.nn.functional.normalize(model.encode_image(img).squeeze(0), dim=0).numpy())
    IV = np.stack(IV)
    texts, towner, tkind = [], [], []
    for i in ORDER:
        texts.append(desc[i]["motif"]); towner.append(i); tkind.append("own")
        texts.append(desc[i]["bio"].split("—")[0].split(" - ")[0].strip()); towner.append(i); tkind.append("own")
    for w in ANCH_CLASS:
        texts.append(w); towner.append(None); tkind.append("class")
    for w in ANCH_BIO:
        texts.append(w); towner.append(None); tkind.append("bio")
    TV = torch.nn.functional.normalize(model.encode_text(tok(texts)), dim=-1).numpy()
    Sx = renorm(IV) @ renorm(TV).T                       # gap-corrected cross-modal cosine similarity
    nearest = [int(np.argmax(Sx[k])) for k in range(len(ORDER))]
    own = sum(towner[j] == ORDER[k] for k, j in enumerate(nearest))
    out = dict(images=[dict(id=i, name=names[i], nearest_phrase=texts[nearest[k]], nearest_owner=towner[nearest[k]],
                            own=towner[nearest[k]] == i) for k, i in enumerate(ORDER)],
               texts=[dict(phrase=t, owner=o, kind=kd) for t, o, kd in zip(texts, towner, tkind)],
               similarity=np.round(Sx, 5).tolist(), own_nearest=int(own))
    json.dump(out, open(a.results / "joint_space.json", "w"), indent=1, ensure_ascii=False)
    for r in out["images"]:
        print(f"  {r['name']:22s} -> '{r['nearest_phrase']}'  {'OWN' if r['own'] else 'other'}")
    print(f"own description nearest: {own} of {len(ORDER)}")
    if a.compare:
        ref = json.load(open(a.compare, encoding="utf-8"))
        same = [r["nearest_phrase"] == s["nearest_phrase"] for r, s in zip(out["images"], ref["images"])]
        print(f"nearest phrase identical to the original run for {sum(same)} of {len(same)} images; "
              f"own-nearest {own} (original {ref['own_nearest']})")


if __name__ == "__main__":
    main()
