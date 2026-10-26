#!/usr/bin/env python3
"""Step 1: the image library of the morphology study (SI "Structures"; SI figure "Structures of the morphology study").

Three populations, every member a binary periodic unit cell (solid = 1) with 100 elements per cell edge (the regular
hexagon keeps its rectangular 173 x 100 cell):
  designs   12 CRAX designs, the SIMP baselines SIMP-KU and SIMP-KΩ, and three binarization twins (the main-text designs
            binarized at physical density 0.5; a sanity check only)
  motifs    the seven canonical motifs (running bond, squashed honeycomb, regular hexagon, Voronoi foam, glass sponge,
            hierarchical, triangulated)
            Each design and motif is read from designs/<id>/ when that folder exists (18 of the 24), binarized by the rule
            in its metadata.json as in the paper: support-rule designs = design.npy > 0.5 (already binary); half-density
            designs (re-optimized, printed-resin and warm-started runs) = unbinarized_physical_density.npy > 0.5 (for
            CRAX-MWΩ, CRAX-MPΩ, CRAX-MWΩ_0.6 and CRAX-MPΩ_0.6 design.npy holds the raw design variables, not the cell). The six cells that
            designs/ does not hold (the three twins, glass sponge, hierarchical, triangulated) are read from
            data/morphology/additional_cells.npz.
  random    40 structures per family at solid fraction 0.350, drawn in family order from one NumPy generator
            (default_rng(20261003)) on the 100 x 100 torus:
              lloyd_voronoi          Voronoi walls of 6-30 seeds after k in {0, 1, 2, 4, 8, 16, 32} periodic Lloyd iterations
                                     (k = 0 is Poisson-Voronoi, large k approaches the centroidal, near-hexagonal packing)
              bimodal_foam           radical axes of power diagrams with 2-5 large and 8-24 small cells, 3 weighted Lloyd
                                     iterations
              labyrinth              band |g| < t of an isotropic Gaussian random field (filter width 3-10 elements)
              stretched_labyrinth    the same with an anisotropic filter (width 3-8, aspect 2-4, random orientation)
              jittered_running_bond  running-bond rows with random brick lengths and random stagger
              strut_network          8-21 random straight struts (two-dimensional Mikado model)
            Every random structure gets the same fillet (periodic Gaussian blur of width 1-2.5 elements, re-cut at the
            0.35 quantile) so that rounded corners do not tell optimized designs from random ones.

Inputs:  designs/<id>/ (design.npy or unbinarized_physical_density.npy, metadata.json); data/morphology/additional_cells.npz
         (one boolean array per id, for the cells not in designs/).
Outputs: results/library.npz (ids + one boolean cell per id), results/library.csv (metadata), results/renders/<id>.png
         (224 px, 2 x 2 cells, dark = solid; the input of the image instruments).

usage: python analysis/morphology/01_build_library.py [--designs DIR] [--additional-cells FILE] [--compare REFERENCE.npz]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import study
from study import FAMILIES, FAMILY_NAME, N, PHI


# ---------------------------------------------------------------- helpers
def grid_pts(n=N):
    yy, xx = np.mgrid[0:n, 0:n]
    return np.c_[(xx.ravel() + 0.5) / n, (yy.ravel() + 0.5) / n]


def tile9(p, w=None):
    off = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)
    P = (p[None, :, :] + off[:, None, :]).reshape(-1, 2)
    return P, (np.tile(w, 9) if w is not None else None)


def wall_field(seeds, weights=None, n=N, k=8):
    """Distance from each element center to the bisector (power diagram: radical axis) of its two nearest generators,
    on the torus; also returns the label of the nearest generator."""
    P, W = tile9(seeds, weights); q = grid_pts(n)
    d, i = cKDTree(P).query(q, k=min(k, len(P)))
    pw = d ** 2 - (W[i] if W is not None else 0.0)
    o = np.argsort(pw, axis=1); i1 = np.take_along_axis(i, o[:, :1], 1)[:, 0]; i2 = np.take_along_axis(i, o[:, 1:2], 1)[:, 0]
    p1 = np.take_along_axis(pw, o[:, :1], 1)[:, 0]; p2 = np.take_along_axis(pw, o[:, 1:2], 1)[:, 0]
    sep = np.linalg.norm(P[i1] - P[i2], axis=1)
    return ((p2 - p1) / (2 * sep)).reshape(n, n), (i1 % len(seeds)).reshape(n, n)


def at_phi(field, phi=PHI, lower=True):
    """Cut a field so that the solid fraction is phi: solid = field < t (lower) or field > t."""
    # a tiny fixed perturbation breaks ties (row-invariant brick fields)
    field = field + 1e-7 * (field.std() + 1e-12) * np.random.default_rng(0).random(field.shape)
    t = np.quantile(field, phi if lower else 1 - phi)
    return (field < t) if lower else (field > t)


def lloyd(seeds, iters, weights=None, n=200):
    """Periodic Lloyd iterations (circular centroid per axis) on an n x n sampling grid."""
    s = seeds.copy()
    for _ in range(iters):
        _, lab = wall_field(s, weights, n=n)
        q = grid_pts(n)
        for j in range(len(s)):
            m = lab.ravel() == j
            if not m.any():
                continue
            ang = 2 * np.pi * q[m]
            s[j] = (np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) / (2 * np.pi)) % 1.0
    return s


def grf(rng, ell, aspect=1.0, theta=0.0, n=N):
    """Gaussian random field: white noise filtered by an (anisotropic) Gaussian, standardized."""
    w = rng.standard_normal((n, n)); kx = np.fft.fftfreq(n)[None, :]; ky = np.fft.fftfreq(n)[:, None]
    c, s = math.cos(theta), math.sin(theta); ku = c * kx + s * ky; kv = -s * kx + c * ky
    lu, lv = ell * math.sqrt(aspect), ell / math.sqrt(aspect)
    g = np.fft.ifft2(np.fft.fft2(w) * np.exp(-2 * np.pi ** 2 * ((ku * lu) ** 2 + (kv * lv) ** 2))).real
    return (g - g.mean()) / g.std()


# ---------------------------------------------------------------- random families
def random_structure(fam, rng):
    """One random structure of family fam, with the common fillet post-process."""
    img, prm = _raw_structure(fam, rng)
    sig = float(rng.uniform(1.0, 2.5)); g = ndimage.gaussian_filter(img.astype(float), sig, mode="wrap")
    prm["fillet_sigma"] = round(sig, 2)
    return at_phi(g, lower=False), prm


def _raw_structure(fam, rng):
    if fam == "lloyd_voronoi":
        ns = int(rng.integers(6, 31)); k = int(rng.choice([0, 1, 2, 4, 8, 16, 32]))
        s = lloyd(rng.random((ns, 2)), k)
        img = at_phi(wall_field(s)[0]); return img, dict(seeds=ns, lloyd=k)
    if fam == "bimodal_foam":
        nb, nsm = int(rng.integers(2, 6)), int(rng.integers(8, 25)); s = rng.random((nb + nsm, 2))
        rb = rng.uniform(0.14, 0.24); w = np.r_[np.full(nb, rb ** 2), np.zeros(nsm)]
        s = lloyd(s, 3, weights=w); img = at_phi(wall_field(s, w)[0]); return img, dict(big=nb, small=nsm, r_big=round(rb, 3))
    if fam == "labyrinth":
        ell = rng.uniform(3, 10); g = grf(rng, ell); img = at_phi(np.abs(g)); return img, dict(ell=round(ell, 2))
    if fam == "stretched_labyrinth":
        ell, a, th = rng.uniform(3, 8), rng.uniform(2, 4), rng.uniform(0, np.pi); g = grf(rng, ell, a, th)
        img = at_phi(np.abs(g)); return img, dict(ell=round(ell, 2), aspect=round(a, 2), theta_deg=round(math.degrees(th), 1))
    if fam == "jittered_running_bond":
        rows = int(rng.choice([4, 5, 6, 8])); h = 1.0 / rows
        q = grid_pts(); x, y = q[:, 0], q[:, 1]; r = np.minimum((y // h).astype(int), rows - 1)
        dist_bed = np.abs(((y + 0.5 * h) % h) - 0.5 * h)                # distance to the nearest bed joint
        dist_head = np.full_like(x, 1.0)
        for j in range(rows):
            # random brick lengths and stagger per row: 1-3 head joints at random positions
            nb = int(rng.integers(1, 4)); cuts = np.sort((rng.random() + np.sort(rng.random(nb))) % 1.0)
            m = r == j
            dd = np.min(np.abs(((x[m, None] - cuts[None, :]) + 0.5) % 1.0 - 0.5), axis=1); dist_head[m] = dd
        img = at_phi(np.minimum(dist_bed, dist_head).reshape(N, N)); return img, dict(rows=rows)
    if fam == "strut_network":
        ns = int(rng.integers(8, 22)); q = grid_pts(); d = np.full(len(q), 9.0)
        for _ in range(ns):
            c, th, L = rng.random(2), rng.uniform(0, np.pi), rng.uniform(0.4, 1.0); u = np.array([math.cos(th), math.sin(th)])
            for off in np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float):
                v = q - (c + off); t = np.clip(v @ u, -L / 2, L / 2); d = np.minimum(d, np.linalg.norm(v - t[:, None] * u, axis=1))
        img = at_phi(d.reshape(N, N)); return img, dict(struts=ns)
    raise ValueError(fam)


def design_cell(i, designs, extra):
    """Binary cell of design or motif i: from designs/<i>/ by its binarization rule, else from the additional cells."""
    d = designs / i
    if (d / "metadata.json").exists():
        rule = json.load(open(d / "metadata.json", encoding="utf-8"))["binarization"]["rule"]
        f = d / ("unbinarized_physical_density.npy" if rule == "half_density" else "design.npy")
        return np.asarray(np.load(f) > 0.5), f"designs/{i}/{f.name} > 0.5 ({rule})"
    if i in extra:
        return np.asarray(extra[i] > 0.5), "additional cells"
    raise FileNotFoundError(f"no cell for {i}: neither {d} nor an entry in the additional-cells file")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--designs", type=Path, default=study.REPO / "designs", help="design folders designs/<id>/")
    ap.add_argument("--additional-cells", type=Path, default=study.DATA / "additional_cells.npz",
                    help="cells not in the design folders (twins, three motifs)")
    ap.add_argument("--out", type=Path, default=study.RESULTS)
    ap.add_argument("--n-random", type=int, default=40, help="random structures per family")
    ap.add_argument("--seed", type=int, default=study.SEED)
    ap.add_argument("--no-renders", action="store_true", help="skip the 224 px renders")
    ap.add_argument("--compare", type=Path, help="reference library.npz: report whether every cell is identical")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    extra = np.load(a.additional_cells) if a.additional_cells.exists() else {}
    items = []
    for i, name, grp, sub in study.DESIGNS:
        img, src = design_cell(i, a.designs, extra)
        print(f"{i:32s} {src}")
        items.append(dict(id=i, name=name, group=grp, sub=sub, family="", params="", img=img))
    for fam in FAMILIES:
        for k in range(a.n_random):
            img, prm = random_structure(fam, rng)
            items.append(dict(id=f"{fam}_{k:02d}", name=f"{FAMILY_NAME[fam]} #{k}", group="random", sub=fam, family=fam,
                              params=json.dumps(prm), img=img))
        print(fam, "done", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_renders:
        (a.out / "renders").mkdir(exist_ok=True)
    for it in items:
        if not a.no_renders:
            study.render(it["img"]).save(a.out / "renders" / f"{it['id']}.png")
        it["phi"] = float(it["img"].mean())
    np.savez_compressed(a.out / "library.npz", ids=np.array([it["id"] for it in items]),
                        **{f"img__{it['id']}": it["img"] for it in items})
    with open(a.out / "library.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name", "group", "sub", "family", "params", "phi", "shape"]); w.writeheader()
        for it in items:
            w.writerow(dict(id=it["id"], name=it["name"], group=it["group"], sub=it["sub"], family=it["family"],
                            params=it["params"], phi=round(it["phi"], 4), shape="x".join(map(str, it["img"].shape))))
    print(f"{len(items)} structures; solid fraction {min(it['phi'] for it in items):.3f}-{max(it['phi'] for it in items):.3f}")
    if a.compare:
        ref = np.load(a.compare)
        diff = [it["id"] for it in items if f"img__{it['id']}" not in ref or not np.array_equal(ref[f"img__{it['id']}"], it["img"])]
        print(f"compare with {a.compare}: {len(items) - len(diff)} of {len(items)} cells identical" + (f"; differ: {diff}" if diff else ""))


if __name__ == "__main__":
    main()
