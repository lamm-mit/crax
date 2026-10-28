"""Step 1: the two build plates of the printed specimens as printable STL meshes, with their manifests (SI Section
S18.1, Table S31, Fig. S17a).

vertical  the lattice and solid dogbones standing on end (load axis = build direction), 78 dogbones in four rows plus
          three z-overcure gauge coupons (print-accuracy checks, not tensile specimens): each part on 2 x 6 pillars
          (1.5 mm diameter, 3.0 mm tall, 1.0 mm cones to 0.9 mm tips) on its lower tab end, rafts of at most 7 items
          (1.2 mm, 45-degree lead-in, rounded corners); 5.2 mm support stack = 104 layers of 0.05 mm. Each specimen
          mask goes through the bottom-up print simulation (unsupported wall stubs removed, 0.05-0.93 % of the solid)
          and is printed from the plate end that loses less material. IDs engraved 0.3 mm on both faces of both tabs.
flat      four solid dogbones lying on their faces (load axis in the layer planes), the print-orientation check: 170
          pillars per specimen under the whole bottom face (0.7 mm tips, <= 4.5 mm spacing, >= 1 mm from the edges),
          one raft per specimen, the same 5.2 mm stack; IDs engraved on the top face.
The plates were sliced in the printer's slicer (settings in print_settings.json) and printed on 1 October 2026.

Input : designs/<key>/ (cells); the vertical-plate layout below (as printed)
Output: <out>/vertical_plate.stl + vertical_plate_manifest.csv, <out>/flat_plate.stl + flat_plate_manifest.csv
        (compare with data/printed/build_plates/; specimen volumes agree to the mesh tolerance)
Requires shapely, trimesh and manifold3d. A full vertical plate takes tens of minutes and a few GB of memory;
--only N builds the first N items only (a quick check against the manifest).

usage: python 01_build_plates.py --plate vertical|flat|both --out DIR [--only N]
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import specimens as S
from common import RESULTS

# As printed: four rows of dogbones (design, raster angle L, replicate); the first gauge coupon closes the last row.
VERTICAL_LAYOUT = [
    [("crax_womega", a, 1) for a in range(0, 180, 15)] + [("regular_hexagon", a, 1) for a in (0, 15, 30)]
    + [("squashed_honeycomb", a, 1) for a in (0, 30, 60, 90)] + [("running_bond", 0, 1)],
    [("solid_vertical", 0, 1)] + [("crax_mwomega", a, 1) for a in (0, 60, 90, 120)] + [("crax_wu", 90, 1)]
    + [("crax_womega", a, 2) for a in range(0, 180, 15)] + [("regular_hexagon", a, 2) for a in (0, 15)],
    [("regular_hexagon", 30, 2)] + [("squashed_honeycomb", a, 2) for a in (0, 30, 60, 90)] + [("running_bond", 0, 2),
    ("solid_vertical", 0, 2)] + [("crax_mwomega", a, 2) for a in (0, 60, 90, 120)] + [("crax_wu", 90, 2)]
    + [("crax_womega", a, 3) for a in range(0, 120, 15)],
    [("crax_womega", a, 3) for a in (120, 135, 150, 165)] + [("regular_hexagon", a, 3) for a in (0, 15, 30)]
    + [("squashed_honeycomb", a, 3) for a in (0, 30, 60, 90)] + [("running_bond", 0, 3), ("solid_vertical", 0, 3)]
    + [("crax_mwomega", a, 3) for a in (0, 60, 90, 120)] + [("crax_wu", 90, 3)],
]
PITCH_X, PITCH_Y = 9.0, 25.0            # item pitch along the plate X and row pitch along Y (mm)
RAFT_SPLIT, RAFT_MARGIN_X, RAFT_MARGIN_Y = 7, 2.0, 2.0
EXTRA_COUPONS = [(14.8, 61.44), (203.9, 61.44)]   # two more gauge coupons at the plate ends, each on its own raft


def label(design, th, rep, prefix="D"):
    return f"{S.ENGRAVED_CODE[design]} {th:03d} {prefix}{rep}"


def vertical_plate(out: Path, only=None):
    import trimesh
    row_slots = VERTICAL_LAYOUT
    n_rows = len(row_slots)
    place = {}
    for ri, row in enumerate(row_slots):
        n_r = len(row) + (1 if ri == n_rows - 1 else 0)
        x_first_r = (S.PLATE_X - ((n_r - 1) * PITCH_X + S.THICK)) / 2
        yc_r = S.PLATE_Y / 2 + (ri - (n_rows - 1) / 2) * PITCH_Y
        for ci in range(n_r):
            place[(ri, ci)] = (x_first_r + ci * PITCH_X, yc_r, ri + 1, ci + 1)
    bodies, manifest = [], []
    supports = f"{S.PIL_ROWS_X}x{S.PIL_COLS_Y} pillars d{S.PIL_D} h{S.PIL_H} + cone to d{S.TIP_D} over {S.CONE_H} mm"
    i = -1
    for ri, row in enumerate(row_slots):
        for ci, (design, th, rep) in enumerate(row):
            i += 1
            if only is not None and i >= only:
                break
            mask, outline, dropped = S.dogbone(S.load_cell(design), th)
            best, res = S.orient(mask, outline); r = res[best]; m = r["kept"]
            x, yc, rown, coln = place[(ri, ci)]; y = yc - m.shape[1] * S.PITCH / 2
            body, vol, svol, z_part = S.build_item_supported(m, x, y, label=label(design, th, rep))
            bodies.append(body)
            manifest.append(dict(item=i + 1, row=rown, col=coln, type="dogbone", design=design, angle=th, rep=rep,
                                 x_center_mm=round(x + S.THICK / 2, 2), y_center_mm=round(yc, 2), plate_end=best,
                                 specimen_bottom_z_mm=round(z_part, 2), top_z_mm=round(z_part + m.shape[0] * S.PITCH, 2),
                                 specimen_volume_mm3=round(vol, 1), support_volume_mm3=round(svol, 1),
                                 removed_pct_of_solid=round(r["removed_pct"], 3), stubs_removed_px=r["stub_px"],
                                 interior_removed_px=r["interior_px"], supports=supports + " on the tab end face",
                                 label=f"engraved {S.ENGRAVE_DEPTH} mm, both faces, both tabs"))
            print(f"item {i + 1} {label(design, th, rep)}: {best}, removed {r['removed_pct']:.2f} %, "
                  f"specimen {vol:.1f} mm3, watertight={body.is_watertight}", flush=True)
    if only is not None:
        write_manifest(out / "vertical_plate_manifest.csv", manifest)
        return
    n_items = sum(len(r) for r in row_slots) + 1
    cm = S.coupon_mask()
    x, yc, rown, coln = place[(n_rows - 1, len(row_slots[-1]))]; y = yc - cm.shape[1] * S.PITCH / 2
    body, vol, svol, z_part = S.build_item_supported(cm, x, y); bodies.append(body)
    manifest.append(coupon_row(n_items, rown, coln, x + S.THICK / 2, yc, z_part, cm, vol, svol, supports))
    for k, (xc_c, yc_c) in enumerate(EXTRA_COUPONS):
        x = xc_c - S.THICK / 2; y = yc_c - cm.shape[1] * S.PITCH / 2
        body, vol, svol, z_part = S.build_item_supported(cm, x, y); bodies.append(body); n_items += 1
        manifest.append(coupon_row(n_items, n_rows + 1 + k, 1, xc_c, yc_c, z_part, cm, vol, svol, supports))
    groups = defaultdict(list)                      # (row, segment) -> items; one raft island per group
    for idx, mrow in enumerate(manifest):
        groups[(mrow["row"], (mrow["col"] - 1) // RAFT_SPLIT)].append(idx)
    islands, raft_vol = [], 0.0
    for gi, key in enumerate(sorted(groups)):
        idxs = groups[key]; gb = trimesh.util.concatenate([bodies[i] for i in idxs]).bounds
        mxi, myi = (2.0, 5.0) if key[0] > n_rows else (RAFT_MARGIN_X, RAFT_MARGIN_Y)     # extra-coupon islands
        x0, x1, y0, y1 = gb[0][0] - mxi, gb[1][0] + mxi, gb[0][1] - myi, gb[1][1] + myi
        raft = S.build_raft(x0, x1, y0, y1); raft_vol += raft.volume
        isl = trimesh.boolean.union([bodies[i] for i in idxs] + [raft], engine="manifold")
        assert isl.is_watertight, f"raft island {gi + 1} union failed"
        for i in idxs:
            manifest[i]["raft"] = f"island {gi + 1} of {len(groups)} ({len(idxs)} items), {S.RAFT_T} mm, {S.RAFT_CHAMFER} mm 45-deg lead-in"
            manifest[i].update(raft_x0_mm=round(x0, 2), raft_x1_mm=round(x1, 2), raft_y0_mm=round(y0, 2), raft_y1_mm=round(y1, 2))
        islands.append(isl)
    plate = trimesh.util.concatenate(islands)
    plate.export(out / "vertical_plate.stl")
    write_manifest(out / "vertical_plate_manifest.csv", manifest)
    b = plate.bounds
    print(f"vertical_plate.stl: {len(islands)} raft islands, volume {sum(i.volume for i in islands) / 1000:.1f} cm3 "
          f"(rafts {raft_vol / 1000:.1f}), layers at 50 um: {int(math.ceil(b[1][2] / 0.05))}", flush=True)


def coupon_row(item, row, col, xc, yc, z_part, cm, vol, svol, supports):
    return dict(item=item, row=row, col=col, type="coupon_gauge", design="z-overcure gauge", angle="", rep="",
                x_center_mm=round(xc, 2), y_center_mm=round(yc, 2), plate_end="row0_at_foot",
                specimen_bottom_z_mm=round(z_part, 2), top_z_mm=round(z_part + cm.shape[0] * S.PITCH, 2),
                specimen_volume_mm3=round(vol, 1), support_volume_mm3=round(svol, 1), removed_pct_of_solid=0,
                stubs_removed_px=0, interior_removed_px=0, supports=supports, label="")


def flat_plate(out: Path, n=4, pitch_y=25.0, tip_d=0.7, grid=4.5, edge=1.0, raft_margin=2.0):
    import trimesh
    P, T = S.PITCH, S.THICK
    z_part = S.RAFT_T + S.PIL_H + S.CONE_H
    outline, _ = S.dogbone_masks()
    L_mm, W_mm = outline.shape[0] * P, outline.shape[1] * P
    pts = S.flat_support_points(outline, grid, edge)
    x0 = (S.PLATE_X - L_mm) / 2
    ys = [S.PLATE_Y / 2 + (i - (n - 1) / 2) * pitch_y for i in range(n)]
    M = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)   # mask frame -> plate: a rotation
    islands, manifest = [], []
    for i, yc in enumerate(ys):
        lab = f"solid 000 F{i + 1}"
        mask, _, _ = S.dogbone(None, 0)
        mesh = S.engrave_labels(S.mask_to_mesh(mask), mask, lab, both_faces=False)
        spec_vol = float(mesh.volume)
        mesh.apply_transform(M); mesh.apply_translation((x0, yc + W_mm / 2, z_part))
        parts, sup_vol = [mesh], 0.0
        for (xm, ym) in pts:
            X, Y = x0 + ym, yc + W_mm / 2 - xm
            pil = trimesh.creation.cylinder(radius=S.PIL_D / 2, height=S.PIL_H + S.TIP_OVL, sections=24)
            pil.apply_translation((X, Y, S.RAFT_T - S.TIP_OVL + (S.PIL_H + S.TIP_OVL) / 2))
            cone = S._frustum(S.PIL_D / 2, S.RAFT_T + S.PIL_H - 0.05, tip_d / 2, z_part + S.TIP_OVL, X, Y, n=24)
            parts += [pil, cone]; sup_vol += pil.volume + cone.volume
        bx0, bx1 = x0 - raft_margin, x0 + L_mm + raft_margin
        by0, by1 = yc - W_mm / 2 - raft_margin, yc + W_mm / 2 + raft_margin
        isl = trimesh.boolean.union(parts + [S.build_raft(bx0, bx1, by0, by1)], engine="manifold")
        assert isl.is_watertight, f"island {i + 1} union failed"
        islands.append(isl)
        manifest.append(dict(item=i + 1, id=lab, orientation="flat (on its face; load axis in the layer planes)",
                             x_center_mm=round(x0 + L_mm / 2, 2), y_center_mm=round(yc, 2),
                             specimen_bottom_z_mm=round(z_part, 2), top_z_mm=round(z_part + T, 2),
                             specimen_volume_mm3=round(spec_vol, 1), support_volume_mm3=round(sup_vol, 1), tips=len(pts),
                             tip_d_mm=tip_d, support_grid_mm=grid,
                             supports=f"{len(pts)} pillars d{S.PIL_D} h{S.PIL_H} + cone to d{tip_d} over {S.CONE_H} mm on the bottom face",
                             raft_x0_mm=round(bx0, 2), raft_x1_mm=round(bx1, 2), raft_y0_mm=round(by0, 2),
                             raft_y1_mm=round(by1, 2), label=f"engraved {S.ENGRAVE_DEPTH} mm, top face, both tabs"))
        print(f"{lab}: {len(pts)} tips, specimen {spec_vol / 1000:.2f} cm3, watertight={isl.is_watertight}", flush=True)
    trimesh.util.concatenate(islands).export(out / "flat_plate.stl")
    write_manifest(out / "flat_plate_manifest.csv", manifest)


def write_manifest(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plate", choices=["vertical", "flat", "both"], default="both")
    ap.add_argument("--out", type=Path, default=RESULTS / "build_plates")
    ap.add_argument("--only", type=int, default=None, help="vertical plate: build only the first N dogbones")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.plate in ("vertical", "both"):
        vertical_plate(a.out, a.only)
    if a.plate in ("flat", "both"):
        flat_plate(a.out)


if __name__ == "__main__":
    main()
