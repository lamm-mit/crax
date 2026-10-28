"""Step 2: designed gauge solid fraction rho_bar of every printed design and direction (SI Section S18.1, Table S32).

Each specimen mask is rebuilt exactly as for printing (specimens.dogbone: D638 Type I outline, lattice rotated inside
the fixed outline, floating islands removed, tab slots on the lattice dogbones, labels engraved rather than cut), then
put through the bottom-up print simulation of the vertical build (specimens.orient keeps the plate end with fewer
removed pixels). The solid fraction is measured on the kept mask:
  phi_gauge50   solid area / outline area over the central 50 mm (the gauge length; used as rho_bar in the paper)
  phi_narrow57  the same over the whole 57 mm narrow section
  phi_lattice   the same over the lattice zone between the clamp zones (115 mm: gauge and both tapers)
  net_min/mean  min / mean over the rows of the 50 mm gauge of the solid width over 13 mm
Replicates differ only in the engraved label, so one mask per design and direction. As a check, the whole-specimen
volume of the mask (kept area x 3.2 mm) is compared with the mesh volume of the as-built manifest (after engraving).
The solids have rho_bar = 1.

Input : designs/<key>/ (cells), data/printed/build_plates/vertical_plate_manifest.csv, flat_plate_manifest.csv
Output: results/gauge_solid_fraction.csv
Runtime about 1 min per design and direction on one CPU core (numpy/scipy/scikit-image/Pillow only).
"""
import time

import numpy as np

import specimens as S
from common import DATA, GAUGE_LENGTH_MM, RESULTS, read_csv, write_csv


def main():
    man = read_csv(DATA / "build_plates" / "vertical_plate_manifest.csv")
    combos = sorted({(r["design"], int(r["angle"])) for r in man if r["type"] == "dogbone"})
    vol_by = {}
    for r in man:
        if r["type"] == "dogbone":
            vol_by.setdefault((r["design"], int(r["angle"])), []).append(float(r["specimen_volume_mm3"]))
    D = S.D638
    rows = []
    for design, th in combos:
        t0 = time.time()
        cell = S.load_cell(design)
        mask, outline, dropped = S.dogbone(cell, th)
        best, res = S.orient(mask, outline)
        kept = res[best]["kept"]
        if best == "rowH_at_foot":                  # orient() flipped the mask; flip back so rows are the original y
            kept = kept[::-1]
        H = kept.shape[0]
        y = (np.arange(H) + 0.5) * S.PITCH
        yc = D["LO"] / 2.0
        g = S.mm2px(S.GRIP_LEN)

        def frac(sel_rows):
            o = outline[sel_rows]; k = kept[sel_rows] & o
            return float(k.sum() / o.sum())

        r50 = np.abs(y - yc) <= GAUGE_LENGTH_MM / 2
        r57 = np.abs(y - yc) <= D["L"] / 2
        rlat = np.zeros(H, bool); rlat[g:H - g] = True
        net = kept[r50].sum(axis=1) / outline[r50].sum(axis=1)
        vol_mask = kept.sum() * S.PITCH ** 2 * S.THICK
        vman = float(np.mean(vol_by[(design, th)]))
        row = dict(design=design, raster_angle=th, load_direction=(th - 90) % 180, plate_end=best,
                   phi_gauge50=round(frac(r50), 5), phi_narrow57=round(frac(r57), 5), phi_lattice=round(frac(rlat), 5),
                   net_min_gauge50=round(float(net.min()), 4), net_mean_gauge50=round(float(net.mean()), 4),
                   cell_solid_fraction=(round(float((cell > 0.5).mean()), 5) if cell is not None else 1.0),
                   islands_dropped_px=dropped, print_removed_pct=round(res[best]["removed_pct"], 3),
                   vol_mask_mm3=round(vol_mask, 1), vol_manifest_mm3=round(vman, 1),
                   vol_rel_diff_pct=round(100 * (vol_mask - vman) / vman, 3))
        rows.append(row)
        print(f"{design:20s} L {th:3d}: phi50 {row['phi_gauge50']:.4f} phi57 {row['phi_narrow57']:.4f} "
              f"removed {row['print_removed_pct']:.3f} % | volume mask {vol_mask:.1f} vs manifest {vman:.1f} "
              f"({row['vol_rel_diff_pct']:+.2f} %) [{time.time() - t0:.1f} s]", flush=True)
    flat = read_csv(DATA / "build_plates" / "flat_plate_manifest.csv")
    solid = next(r for r in rows if r["design"] == "solid_vertical")
    rows.append(dict(design="solid_flat", raster_angle="", load_direction="", plate_end="flat (on its face)",
                     phi_gauge50=1.0, phi_narrow57=1.0, phi_lattice=1.0, net_min_gauge50=1.0, net_mean_gauge50=1.0,
                     cell_solid_fraction=1.0, islands_dropped_px=0, print_removed_pct=0.0,
                     vol_mask_mm3=solid["vol_mask_mm3"],
                     vol_manifest_mm3=round(float(np.mean([float(r["specimen_volume_mm3"]) for r in flat])), 1),
                     vol_rel_diff_pct=""))
    for r in rows:                                   # the solid dogbones carry no lattice direction
        if r["design"].startswith("solid"):
            r["load_direction"] = ""
    write_csv(RESULTS / "gauge_solid_fraction.csv", rows)
    print(f"wrote {RESULTS / 'gauge_solid_fraction.csv'}")


if __name__ == "__main__":
    main()
