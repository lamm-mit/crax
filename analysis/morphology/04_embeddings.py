#!/usr/bin/env python3
"""Step 4 (optional, needs PyTorch): image embeddings of every render (SI "Image embeddings").

Two pretrained, non-generative image encoders used as fixed feature extractors:
  dino  DINOv2 ViT-S/14 (torch hub facebookresearch/dinov2, model dinov2_vits14), ImageNet normalization, 384-d class token
  clip  CLIP ViT-B/32 image tower (OpenCLIP, LAION-2B weights laion2b_s34b_b79k), 512-d
Each 224 px render is embedded in its eight dihedral transforms; the eight unit vectors are averaged and renormalized, so
orientation cannot pass for novelty. Model weights are downloaded by torch.hub / open_clip on first use (about 0.1 and
0.6 GB). The stored embeddings of the paper are data/morphology/embeddings.npz; step 5 reads those by default, so this
step is needed only to re-derive them (GPU optional; CPU takes a few minutes).

Requires: torch, open_clip_torch, Pillow (pip install torch open_clip_torch).
Inputs:  results/library.csv, results/renders/ (step 1).
Output:  results/embeddings.npz (ids, dino [264 x 384], clip [264 x 512]).

usage: python analysis/morphology/04_embeddings.py [--compare data/morphology/embeddings.npz]
"""
import argparse
from pathlib import Path

import numpy as np

import study


def embed_all(ids, renders):
    import open_clip
    import torch
    from PIL import Image
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    clip, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); clip = clip.eval().to(dev)
    E = {"dino": [], "clip": []}
    for n, i in enumerate(ids):
        img = Image.open(renders / f"{i}.png").convert("RGB")
        augs = list(study.dihedral(img))
        x = torch.stack([torch.from_numpy(np.asarray(a, np.float32) / 255.0).permute(2, 0, 1) for a in augs]).to(dev)
        v = torch.nn.functional.normalize(dino((x - mean) / std), dim=-1).mean(0); E["dino"].append(torch.nn.functional.normalize(v, dim=0).cpu().numpy())
        xc = torch.stack([prep(a) for a in augs]).to(dev)
        v = torch.nn.functional.normalize(clip.encode_image(xc), dim=-1).mean(0); E["clip"].append(torch.nn.functional.normalize(v, dim=0).cpu().numpy())
        if n % 40 == 0:
            print("embedded", n, i, flush=True)
    return {k: np.stack(v) for k, v in E.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=study.RESULTS)
    ap.add_argument("--out", type=Path, default=None, help="default: results/embeddings.npz")
    ap.add_argument("--compare", type=Path, help="stored embeddings: report the smallest cosine similarity per instrument")
    a = ap.parse_args()
    ids = [m["id"] for m in study.read_meta(a.results)]
    E = embed_all(ids, a.results / "renders")
    out = a.out or a.results / "embeddings.npz"
    np.savez(out, ids=np.array(ids), **E)
    print("wrote", out)
    if a.compare:
        z = np.load(a.compare); assert list(z["ids"]) == ids
        for k in ("dino", "clip"):
            cos = (E[k] * z[k]).sum(1)
            print(f"{k}: cosine similarity with {a.compare.name}: min {cos.min():.6f}, median {np.median(cos):.6f}")


if __name__ == "__main__":
    main()
