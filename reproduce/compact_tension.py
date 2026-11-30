#!/usr/bin/env python3
"""Virtual compact-tension (CT) specimens: K_Q of each design in six lattice directions at two brittleness levels.

Produces: the rows behind SI Figs. S9 (specimen, load-displacement curves, crack paths) and S10 (CT roses), SI Table
S18 (virtual compact-tension specimens, six directions) and, through the saved damage frames, the crack paths of
main-text Fig. 5g and SI Fig. S11c (``crack_paths.py``). ``analyze_compact_tension.py`` makes Table S18.

Protocol (``configs/evaluation/compact_tension.json``; ``crax.make_specimen("ct", ...)``): ASTM E399 proportions
built at the simulation pitch (100 elements per cell, h = 0.01 cell, l = 0.025 cell): W = 50.8 mm / 4.333 mm = 11.72
cells from the load line to the back face, length 1.25 W, height 1.2 W, pin holes of diameter 0.25 W centred 0.275 W
above and below the crack plane, a solid frame from the front face to 0.5 W, a notch 2 mm (0.46 cell) wide to
a_n = 0.45 W with a 60-degree V tip, and the lattice (binary cell, rotated by the label L) in the rest; islands cut
loose by the outline are removed and the mask is padded with void to multiples of 16. Pins: the nodes of each hole
boundary within +-15 degrees of the load line (``boundary.arc_deg``), the upper arc displaced rigidly by u_y = u, the
lower arc held, u_x = 0 at each arc apex; a solid ring 0.3 cell wide around each hole with 100 times the strength and
toughness (elastic bearing); a seeded crack of one node row at d = 1 from the notch tip to a = 0.50 W. Loading:
production material (l_ch/L = 1.64) u to 0.24 cell in 96 steps x 6 sweeps; ``--regime printed`` (G_c = 5.0176e-5,
l_ch/L = 0.103) u to 0.09 in 90 x 6. Four realizations (seed 424242) of the periodic K-L basis on the specimen grid,
the same for every design. Displacement solves: warm-started multigrid CG (``crax.grid_solver``).
K_Q = P f / sqrt(W) with the E399 factor f(0.5) = 9.659 in the rows; Table S18 rescales it to the finite-element
factor of this specimen, 9.429 (``analyze_compact_tension.py``).

Inputs: ``designs/<key>/`` (support-rule binaries; CRAX-MWΩ at the 0.5 level set of its physical density), the
protocol file. Outputs (``reproduce/results/compact_tension/``): ``compact_tension_rows.csv`` (schema of
``data/cracked_specimens/compact_tension_rows.csv``), ``masks/ct_<design>_L<LLL>.npy`` and ``masks/geometry.json``,
``curves/``, ``fields/<regime>/<design>_L<LLL>/<design>__<seed>__<i>_history.npz`` (damage on the node grid every 4th
load step as float16, reactions, displacements, rho; the input of ``crack_paths.py``). Resumable.

Cost (development log): about 50 min per 4-realization job on a V100 with the multigrid solver (2.07 million elements,
compile about 2 min); 6 designs x 6 directions (production) plus 7 x 6 (printed regime) = 78 jobs, about 65 GPU-hours.
Host memory about 15 GB per job (request 40 GB); GPU memory about 10 GB.

Quick mode: 20 elements per cell (the specimen keeps its size in cells, h = 0.05), 6 x 1 load steps, one realization,
label 90, one design; the lattice mask is built and saved, but the solid CT specimen is simulated (at 20 elements per
cell the struts disconnect and the displacement solve does not converge). The run only checks the pipeline.

Examples::

    python reproduce/compact_tension.py --designs crax_womega --labels 0 90
    python reproduce/compact_tension.py --regime printed       # 7 designs x 6 labels at l_ch/L = 0.103
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy import ndimage as ndi

import common
import crax

CELL_MM = 13.0 / 3.0            # printed cell size: three cells across the 13 mm dogbone gauge
W_MM, NOTCH_MM, NOTCH_DEPTH, FRAME = 50.8, 2.0, 0.45, 0.5
PAD_TO = 16
E399_F = crax.specimens.e399_factor(0.5)
DESIGNS = {"production": ("crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb",
                          "regular_hexagon"),
           "printed": ("crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon",
                       "crax_mwomega")}
FIELDS = ["design", "regime", "l_ch_over_L", "angle_label_deg", "phi_deg", "test", "tiling", "cells", "cell_angle",
          "seed", "sample", "work", "peak_load", "final_mean_damage", "final_max_damage", "K_Q_e399", "a_over_W",
          "W_cells"]


def lattice_field(raster: np.ndarray, theta_deg: float, shape_px, px_per_cell: int) -> np.ndarray:
    """Rotated periodic tiling of a cell raster covering ``shape_px`` (rows = y, columns = x), cut like a printed
    coupon: the load axis is the row axis, so the cell x axis lies along the crack (across the load) at theta = 0."""
    zoom = px_per_cell / raster.shape[1]
    cell = ndi.zoom(raster, zoom, order=1) if zoom != 1.0 else raster
    cy, cx = cell.shape
    Hpx, Wpx = shape_px
    diag = int(np.ceil(math.hypot(Wpx, Hpx)))
    big = np.tile(cell, (diag // cy + 3, diag // cx + 3))
    if abs(theta_deg) > 1e-9:
        big = ndi.rotate(big, float(theta_deg), reshape=False, order=1, mode="grid-wrap")
    y0, x0 = big.shape[0] // 2 - Hpx // 2, big.shape[1] // 2 - Wpx // 2
    return np.clip(big[y0:y0 + Hpx, x0:x0 + Wpx], 0.0, 1.0)


def ct_mask(raster, angle: float, px_per_cell: int = 100, pad_to: int = PAD_TO):
    """Mask (True = material) and geometry (cells) of the E399 CT specimen with the lattice ``raster`` at ``angle``
    (``raster=None``: the solid specimen). Dimensions are laid out in millimetres at the printed cell size, as the
    printed specimens, and converted to cells."""
    pitch = CELL_MM / px_per_cell
    L, H = 1.25 * W_MM, 1.2 * W_MM
    Lpx, Hpx = int(round(L / pitch)), int(round(H / pitch))
    yy, xx = np.mgrid[0:Hpx, 0:Lpx]
    x, y = (xx + 0.5) * pitch, (yy + 0.5) * pitch
    yc, xl = H / 2, 0.25 * W_MM
    holes = (((x - xl) ** 2 + (y - (yc + 0.275 * W_MM)) ** 2 <= (0.125 * W_MM) ** 2)
             | ((x - xl) ** 2 + (y - (yc - 0.275 * W_MM)) ** 2 <= (0.125 * W_MM) ** 2))
    x_tip = xl + NOTCH_DEPTH * W_MM
    Lv = (NOTCH_MM / 2) / math.tan(math.radians(30))
    notch = (((x <= x_tip - Lv) & (np.abs(y - yc) <= NOTCH_MM / 2))
             | ((x > x_tip - Lv) & (x <= x_tip) & (np.abs(y - yc) <= (x_tip - x) * math.tan(math.radians(30)))))
    outline = ~holes & ~notch
    if raster is None:
        mask = outline
    else:
        mask = outline & ((x <= FRAME * W_MM) | (lattice_field(raster, angle, (Hpx, Lpx), px_per_cell) > 0.5))
    lab, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    if n > 1:
        mask = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    ph, pw = (-mask.shape[0]) % pad_to, (-mask.shape[1]) % pad_to
    mask = np.pad(mask, ((0, ph), (0, pw)), constant_values=False)
    r3 = lambda v: round(v, 3)                         # the printed geometry is defined to 1 micrometre
    geometry = {"W": W_MM / CELL_MM, "length": r3(L) / CELL_MM, "height": r3(H) / CELL_MM,
                "hole_radius": 0.125 * W_MM / CELL_MM, "hole_x": r3(xl) / CELL_MM,
                "hole_y": [r3(yc - 0.275 * W_MM) / CELL_MM, r3(yc + 0.275 * W_MM) / CELL_MM],
                "crack_plane_y": r3(yc) / CELL_MM, "notch_tip_x": r3(x_tip) / CELL_MM,
                "frame_to_x": r3(FRAME * W_MM) / CELL_MM, "notch_width": NOTCH_MM / CELL_MM,
                "nelx": int(mask.shape[1]), "nely": int(mask.shape[0])}
    return mask, geometry


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None)
    ap.add_argument("--labels", nargs="+", type=float, default=None, help="lattice rotation labels L (degrees)")
    ap.add_argument("--regime", choices=("production", "printed"), default="production")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--no-frames", action="store_true", help="do not save damage frames (crack paths need them)")
    args = ap.parse_args()

    cfg = common.load_config("compact_tension")
    material_key = "production" if args.regime == "production" else "printed_regime"
    problem = common.problem_from_config(cfg, material_key=material_key)
    load = cfg["loading"][material_key]
    spec = cfg["specimen"]
    labels = args.labels or cfg["lattice_angles_deg"]
    keys = args.designs or list(DESIGNS[args.regime])
    n_samples = args.samples or int(cfg["realizations"]["samples_per_seed"])
    seed = int(cfg["realizations"]["seeds"][0])
    steps, sweeps, px = int(load["steps"]), int(load["sweeps"]), 100
    if args.quick:
        labels = args.labels or [90]
        keys = keys[:1] if args.designs is None else keys
        n_samples, steps, sweeps, px = 1, 6, 1, 20
    lch = problem.material.characteristic_length
    out = args.out or common.output_dir("compact_tension", args.quick)
    for sub in ("masks", "curves", "fields"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    writer = common.RowWriter(out / "compact_tension_rows.csv", FIELDS,
                              ("design", "regime", "angle_label_deg", "seed", "sample"))
    ct_options = {"a_over_w": float(spec["a_over_W"]), "arc_deg": float(cfg["boundary"]["arc_deg"]), "crack_rows": 1,
                  "bearing_delta": float(spec["bearing_ring"]["width_cells"]),
                  "bearing_factor": float(spec["bearing_ring"]["strength_and_toughness_factor"])}
    common.write_json(out / f"protocol_{args.regime}.json",
                      {"config": "configs/evaluation/compact_tension.json", "problem": crax.to_dict(problem),
                       "loading": {"amplitude": load["max_displacement"], "steps": steps, "sweeps": sweeps},
                       "ct_options": ct_options, "labels": labels, "designs": keys, "quick": args.quick,
                       "devices": common.device_summary()})
    for key in keys:
        raster = common.binary_cell(key)
        if px != 100:
            raster = raster[::100 // px, ::100 // px]
        for L in labels:
            L_label = int(L) if float(L).is_integer() else float(L)
            if all(writer.has(design=key, regime=args.regime, angle_label_deg=L_label, seed=seed, sample=i)
                   for i in range(n_samples)):
                continue
            mask, geometry = ct_mask(raster, float(L), px, PAD_TO if px == 100 else 32)
            np.save(out / "masks" / f"ct_{key}_L{int(round(float(L))):03d}.npy", mask)
            if args.quick:     # a 20-element cell disconnects the struts: simulate the solid specimen instead
                mask, geometry = ct_mask(None, 0.0, px, 32)
            (out / "masks" / "geometry.json").write_text(json.dumps(geometry, indent=1), encoding="utf-8")
            specimen = crax.make_specimen(
                "ct", raster, beta=float(cfg["design_processing"]["projection_beta"]), problem=problem,
                loading=crax.Loading(amplitude=float(load["max_displacement"]), steps=steps, sweeps=sweeps),
                mask=mask, ct_geometry=geometry, ct_options=dict(ct_options),
                disorder=common.disorder_from_config(cfg))
            info = specimen.info
            fields = specimen.realizations(seed, n_samples)
            fdir = out / "fields" / args.regime / f"{key}_L{int(round(float(L))):03d}"
            fdir.mkdir(parents=True, exist_ok=True)
            for i in range(n_samples):
                if writer.has(design=key, regime=args.regime, angle_label_deg=L_label, seed=seed, sample=i):
                    continue
                r = specimen.simulate(fields["strength_multiplier"][i], fields["toughness_multiplier"][i],
                                      history=not args.quick)
                u = np.asarray(r["displacements"])
                R = np.abs(np.asarray(r["reactions"]))
                P = float(r["peak_reaction"])
                kq = P * E399_F / math.sqrt(info["W_cells"])
                np.save(out / "curves" / f"{args.regime}__{key}__L{int(round(float(L))):03d}__{seed}__{i}.npy",
                        np.stack([u, R]))
                if not args.no_frames:
                    np.savez_compressed(fdir / f"{key}__{seed}__{i}_history.npz", every=4,
                                        damage_history=np.asarray(r["damage_history"])[::4].astype(np.float16),
                                        reactions=R, displacements=u, rho=np.asarray(r["rho"]).astype(np.float16),
                                        nelx=specimen.solver.nelx, nely=specimen.solver.nely,
                                        crack_x_from=info["crack_x_from"], crack_x_to=info["crack_x_to"],
                                        crack_y=info["crack_y"], h=specimen.solver.h, geometry=json.dumps(geometry))
                writer.write({"design": key, "regime": args.regime, "l_ch_over_L": round(lch, 3),
                              "angle_label_deg": L_label, "phi_deg": int(round(float(L) + 90)) % 180, "test": "ct",
                              "tiling": "ct1T", "cells": info["area_cells"], "cell_angle": float(L), "seed": seed,
                              "sample": i, "work": float(r["absorbed_work"]), "peak_load": P,
                              "final_mean_damage": float(np.asarray(r["mean_damage"])[-1]),
                              "final_max_damage": float(np.asarray(r["max_damage"])[-1]), "K_Q_e399": kq,
                              "a_over_W": info["a_over_W"], "W_cells": info["W_cells"]})
                common.log(f"{args.regime} {key} L {L_label} sample {i}: peak {P:.5e} K_Q(E399) {kq:.5f}")
    writer.close()
    common.log(f"wrote {out / 'compact_tension_rows.csv'}")


if __name__ == "__main__":
    main()
