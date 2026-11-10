#!/usr/bin/env python3
"""Single-member knockouts: peak load of each design with one void disc carved at each of 12 medial-axis sites.

Produces: the rows behind SI Table S20 (defect tolerance) and SI Fig. S12 (knockout sites and robustness r);
``analyze_knockouts.py`` makes the table.

Protocol (``configs/evaluation/knockout.json``): physical density of the binary design at beta 1024 on the native
100 x 100 grid (filter r_min 2.5 elements); 12 sites picked by farthest-point sampling (periodic metric) among solid
elements (density > 0.9) at least 3 elements from the nearest void, starting from the densest element, so that the
disc fits inside the solid; at each site a void disc of radius 3 elements is carved (27-29 elements, 0.8 % of the
solid); the intact and each defected density are solved without filter (``crax.simulate_density``) at resolution 100
(l = 0.025 = 2.5 elements), 136 load steps x 6 sweeps to 2 % uniaxial strain along x, on 16 fresh periodic
realizations of the 100 x 100 cell (seeds 424242-424245 x samples 0-3), the same for the intact and defected cells.
Robustness of a site: r = peak (defected) / peak (intact) on the same realization, averaged over realizations.

Inputs: ``designs/<key>/``, the protocol file. Outputs (``reproduce/results/knockouts/``): ``knockout_sites.csv`` and
``knockout_rows.csv`` (schemas of ``data/knockouts/``), resumable. The sites depend only on the design and agree
exactly with ``data/knockouts/knockout_sites.csv``.

Cost: 13 variants x 16 realizations = 208 simulations per design at resolution 100 (about 1 min each on a V100;
about 4 GPU-hours per design, about 30 for the seven designs of Table S20); a few GB of GPU memory. On a CPU one
simulation takes about 5 min.

Quick mode: designs subsampled to 50 x 50 (sites, disc and realizations on that grid, disc radius 1.5 elements),
3 sites, 8 x 1 load steps, one realization, one design.

Examples::

    python reproduce/knockouts.py --designs running_bond
    python reproduce/knockouts.py                       # the seven designs of Table S20
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage

import common
import crax

KNOCKOUT_DESIGNS = ("simp_ku", "crax_wu_lv", "simp_komega", "voronoi_foam", "crax_wu", "squashed_honeycomb",
                    "running_bond")
FIELDS = ["design", "tiling", "cells", "site", "mode", "site_y", "site_x", "n_defects", "seed", "sample",
          "peak_load", "work", "removed_elems", "removed_frac"]


def medial_candidates(rho: np.ndarray, min_rho: float, radius: float) -> np.ndarray:
    """Solid elements at least ``radius`` elements from any void (periodic distance), so a disc fits inside."""
    solid = rho > min_rho
    if not solid.any():
        solid = rho > 0.5
    ny, nx = solid.shape
    dist = ndimage.distance_transform_edt(np.tile(solid, (3, 3)))[ny:2 * ny, nx:2 * nx]
    cand = np.argwhere(dist >= radius)
    return cand if len(cand) else np.argwhere(solid)


def pick_sites(rho: np.ndarray, k: int, radius: float, min_rho: float = 0.9) -> list:
    """``k`` sites by farthest-point sampling (periodic metric) from the densest candidate."""
    ny, nx = rho.shape
    cand = medial_candidates(rho, min_rho, radius)
    sites = [tuple(int(v) for v in cand[np.argmax(rho[cand[:, 0], cand[:, 1]])])]

    def dist2(a, b):
        dy = (a[:, 0] - b[0] + ny // 2) % ny - ny // 2
        dx = (a[:, 1] - b[1] + nx // 2) % nx - nx // 2
        return dy * dy + dx * dx

    d = dist2(cand, sites[0])
    while len(sites) < k:
        s = tuple(int(v) for v in cand[int(np.argmax(d))])
        sites.append(s)
        d = np.minimum(d, dist2(cand, s))
    return sites


def carve(rho: np.ndarray, centre, radius: float) -> np.ndarray:
    """Zero a periodic disc of ``radius`` elements at ``centre``."""
    ny, nx = rho.shape
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    keep = (oy * oy + ox * ox) <= radius * radius
    out = rho.copy()
    out[(centre[0] + oy[keep]) % ny, (centre[1] + ox[keep]) % nx] = 0.0
    return out


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None)
    ap.add_argument("--sites-only", action="store_true", help="only pick and write the sites (seconds)")
    args = ap.parse_args()

    cfg = common.load_config("knockout")
    problem = common.problem_from_config(cfg)
    disorder = common.disorder_from_config(cfg)
    load, ko, real = cfg["loading"], cfg["knockout"], cfg["realizations"]
    n_sites, radius = int(ko["sites"]), 3.0
    seeds, n_samples = [int(s) for s in real["seeds"]], int(real["samples_per_seed"])
    loading = crax.Loading(amplitude=float(load["max_strain"]), steps=int(load["steps"]), sweeps=int(load["sweeps"]))
    keys = args.designs or list(KNOCKOUT_DESIGNS)
    factor = 1
    if args.quick:
        keys = keys[:1] if args.designs is None else keys
        n_sites, radius, factor = 3, 1.5, 2
        seeds, n_samples = seeds[:1], 1
        loading = dataclasses.replace(loading, steps=8, sweeps=1)
    out = args.out or common.output_dir("knockouts", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    site_rows = []
    writer = None if args.sites_only else common.RowWriter(out / "knockout_rows.csv", FIELDS, ("design", "site", "seed", "sample"))
    for key in keys:
        design = common.load_designs([key], quick=args.quick, factor=factor)[key]
        rho = np.asarray(crax.physical_density(design, problem, beta=float(cfg["design_processing"]["projection_beta"])))
        sites = pick_sites(rho, n_sites, radius)
        site_rows += [{"design": key, "site": f"s{i:02d}", "site_y": s[0], "site_x": s[1]} for i, s in enumerate(sites)]
        common.log(f"{key}: sites {sites}")
        if writer is None:
            continue
        nely, nelx = rho.shape
        prob = dataclasses.replace(problem, nelx=nelx, nely=nely)
        solver = crax.make_solver(prob, loading)
        variants = [("intact", -1, rho)] + [(f"s{i:02d}", i, carve(rho, s, radius)) for i, s in enumerate(sites)]
        solid = float(rho.sum())
        for seed in seeds:
            fields = crax.realizations(prob, seed=seed, n_samples=n_samples, disorder=disorder)
            for j in range(n_samples):
                real_j = (fields["strength_multiplier"][j], fields["toughness_multiplier"][j])
                for name, idx, density in variants:
                    if writer.has(design=key, site=name, seed=seed, sample=j):
                        continue
                    r = crax.simulate_density(density, prob, loading, realization=real_j, solver=solver)
                    removed = solid - float(density.sum())
                    writer.write({"design": key, "tiling": "1x1", "cells": 1, "site": name,
                                  "mode": "intact" if idx < 0 else "single",
                                  "site_y": -1 if idx < 0 else sites[idx][0], "site_x": -1 if idx < 0 else sites[idx][1],
                                  "n_defects": 0 if idx < 0 else 1, "seed": seed, "sample": j,
                                  "peak_load": r.peak_stress, "work": r.work, "removed_elems": removed,
                                  "removed_frac": removed / solid})
                    common.log(f"{key} {name} seed {seed} sample {j}: peak {r.peak_stress:.6e}")
    if writer is not None:
        writer.close()
    with open(out / "knockout_sites.csv", "w", encoding="utf-8") as fh:
        fh.write("design,site,site_y,site_x\n")
        for s in site_rows:
            fh.write(f"{s['design']},{s['site']},{s['site_y']},{s['site_x']}\n")
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
