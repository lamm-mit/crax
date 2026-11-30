#!/usr/bin/env python3
"""Panel functions for how the designs fail. The former Fig. 6 (mechanisms) was merged with the former Fig. 5 (motifs)
into the main-text Fig. 5 on 2026-11-09; this module no longer draws a figure of its own. Its panels are used by

  fig5_motifs_failure.py   main-text Fig. 5d (final supercell damage), 5e (dominant-row damage share against the SENT
                           toughness swing), 5f (toughness swing against the wall-normal coverage gap), 5g (mean
                           crack deflection against the fabric anisotropy A)
  si_fig11_mechanisms.py     SI Fig. S11a (supercell damage without the frames of 5d), S11b (two routes),
                           S11c (compact-tension deflection by load direction)

The former panels "crack delocalization" (fraction of cells damaged against the dominant-row damage share) and the
supercell size ladder with its colour legend are not in the current figures and were removed (the size ladder is in
si_fig06_scale_transfer.py).

Data:
  supercell damage   data/scale_transfer/supercell_4x4_damage/ (history of realization 0 along x and y; final damage of
                     realizations 0-2), stored element and nodal arrays x-major (index = ix * nely + iy), transposed to
                     (nely, nelx) here
  two routes         data/scale_transfer/single_cell_curves.npz, supercell_rows.csv (evaluation run supercell_small)
  damage share       data/cracked_specimens/sent_crack_geometry.json ("deloc": share of the damage in the most-damaged
                     cell row, per lattice angle and realization)
  toughness swing    data/cracked_specimens/sent_rows.csv (seed 424242; max / min of the direction-mean peak loads)
  coverage gap       designs/<key>/design.npy (wall-normal histogram computed here)
  CT deflection      data/cracked_specimens/compact_tension_crack_paths_by_design.csv,
                     compact_tension_crack_paths_summary.json
  mean |theta|       data/cracked_specimens/compact_tension_crack_paths.csv (+ _by_design.csv for A),
                     data/printed/crack_paths.csv

Every number a panel prints is collected in NUM (written by the figure scripts to out/<figure>_numbers.json).
"""
import csv
import json
import math

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter, maximum_filter

import style as st
from estimators import spearman_exact

RC = {"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4,
      "ytick.major.size": 2.4, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "lines.solid_capstyle": "butt"}
FS, FS_S, FS_TITLE = st.BODY, st.SMALL, st.TITLE
TEXT, SOFT, MUTE, RULE = st.TEXT, st.SOFT, st.MUTE, st.RULE
DAMAGE, WALLS = st.DAMAGE, st.WALLS
BOLD = "bold"
W = st.FULL_W
PT = 1 / 72                                                         # in per pt
NUM = {}
SC = st.DATA / "scale_transfer"
CS_DIR = st.DATA / "cracked_specimens"
CRAX = ("crax_womega", "crax_wu_lv", "crax_wu")
SYM = {"crax_womega": "none", "crax_wu_lv": "none", "crax_wu": "none", "voronoi_foam": "none",
       "running_bond": "2mm", "squashed_honeycomb": "2mm", "simp_ku": "2mm", "simp_komega": "4mm",
       "regular_hexagon": "p6m"}                                    # point-symmetry class (marker shape)
SYMMK = {"none": "o", "2mm": "^", "4mm": "s", "p6m": "h"}
PHYS_RHO = {"crax_wu_lv": 0.368, "running_bond": 0.384}             # physical solid fraction at beta 1024
SENT_KEYS = ["crax_womega", "crax_wu_lv", "crax_wu", "voronoi_foam", "running_bond", "squashed_honeycomb",
             "regular_hexagon", "simp_komega", "simp_ku"]

# ------------------------------------------------------------------ layout (in)
# supercell rows: tile m, gap g, group separation sep, row gap rg, load-path axes at ax_x (width ax_w)
A_GEOM = dict(m=0.64, g=0.042, sep=0.15, rg=0.085, ax_x=1.02, ax_w=1.20, bot=0.38, top_h=0.45)
H_A = A_GEOM["bot"] + 3 * A_GEOM["m"] + 2 * A_GEOM["rg"] + A_GEOM["top_h"]
H_2 = 2.00                                          # two routes (SI Fig. S11b)
H_3 = 2.00                                          # CT deflection (SI Fig. S11c)
W_BCD = 5.7 / 2.54
W_E = 2.92
A_ROWS = ["crax_wu", "running_bond", "squashed_honeycomb"]
A_ROWS_SCALE = ["crax_womega", "crax_wu", "running_bond", "squashed_honeycomb"]   # load-path y range over these


def fig_text(fig, x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    kw.setdefault("color", TEXT)
    return st.text_in(fig, x, y, s, **kw)


def save(fig, fig_name, panel):
    return st.save_panel(fig, fig_name, panel, pdf_dpi=600)


# ================================================================== supercell damage
def xmajor_to_grid(a, nelx, nely):
    """stored x-major (ix * n_y + iy) -> (n_y, n_x) grid"""
    return np.asarray(a, np.float32).reshape(nelx, nely).T


def nodal_to_elem_grid(n, nelx, nely):
    g = xmajor_to_grid(n, nelx + 1, nely + 1)
    return 0.25 * (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:])


def damage_map(ax, solid, dmg):
    """light walls + damage on solid elements, dilated by one element so 2-3 element cracks survive print scaling"""
    ax.imshow(solid, cmap=WALLS, origin="lower", vmin=0, vmax=1, interpolation="antialiased")
    d = maximum_filter(np.where(solid, dmg, 0.0), size=3, mode="wrap")
    ax.imshow(np.where(d > 0.05, d, np.nan), cmap=DAMAGE, origin="lower", vmin=0, vmax=1, interpolation="nearest")
    st.tile_axes(ax, lw=0.6)


def load_hist(deg, k):
    z = np.load(SC / "supercell_4x4_damage" / f"{k}_{deg}_history.npz")
    nelx, nely, ev = int(z["nelx"]), int(z["nely"]), int(z["every"])
    ed = np.asarray(z["element_damage_history"], np.float32).reshape(-1, nelx, nely).transpose(0, 2, 1)
    rho = np.asarray(z["rho"], np.float32)
    return dict(ed=ed, solid=rho > 0.5, rho_bar=float(rho.mean()), eps=np.asarray(z["displacements"], float),
                R=np.abs(np.asarray(z["reactions"], float)), every=ev, cells=int(z["cells"]), nelx=nelx, nely=nely)


def final_damage(deg, k, s, nelx, nely):
    z = np.load(SC / "supercell_4x4_damage" / f"{k}_{deg}_field{s}_final.npz")
    return nodal_to_elem_grid(z["final_damage"], nelx, nely)


def pick_frames(h):
    """frames on each design's own load path: nearest the peak, first after the load falls below half the peak, last"""
    R, ev, nf = h["R"], h["every"], h["ed"].shape[0]
    ip = int(np.argmax(R))
    idrop = next((i for i in range(ip, len(R)) if R[i] < 0.5 * R[ip]), len(R) - 1)
    fp = min(int(math.floor(ip / ev + 0.5)), nf - 1)                  # frame i = load step index i * every
    fd = min(max(int(math.ceil(idrop / ev)), fp + 1), nf - 1)
    return [fp, fd, nf - 1], ip, idrop


def damage_colorbar(fig, x, y, w=0.50, h=0.07):
    """damage colour bar with its label left of it; (x, y) = lower-left corner of the bar (in)"""
    ca = st.ax_in(fig, x, y, w, h)
    ca.imshow(np.linspace(0, 1, 256)[None, :].repeat(2, 0), cmap=DAMAGE, aspect="auto", extent=[0, 1, 0, 1])
    ca.set_yticks([])
    ca.set_xticks([0, 1])
    ca.tick_params(length=1.5, pad=1)
    for sp in ca.spines.values():
        sp.set_visible(False)
    fig_text(fig, x - 0.06, y + h / 2, "damage", ha="right", va="center")


def panel_supercell_si(fig_name, m=0.95):
    """SI Fig. S11a: load path of realization 0 along x with the peak and half-load frames, and the final damage of
    realizations 1 and 2 along x (the end of realization 0 along x and the end along y are main-text Fig. 5d);
    tiles of m in."""
    _, g, sep, rg, ax_x, ax_w = (A_GEOM[k] for k in ("m", "g", "sep", "rg", "ax_x", "ax_w"))
    x_ev = ax_x + ax_w + 0.16
    x_fl = x_ev + 2 * m + g + sep
    bot, top_h = A_GEOM["bot"], A_GEOM["top_h"]
    nr = len(A_ROWS)
    HS = bot + 3 * m + 2 * rg + top_h
    assert x_fl + 2 * m + g <= W + 1e-6, x_fl + 2 * m + g
    fig = plt.figure(figsize=(W, HS))
    yb = [bot + (nr - 1 - i) * (m + rg) for i in range(nr)]
    num = {}
    H0 = {k: load_hist("deg000", k) for k in A_ROWS_SCALE}
    smax = max((h["R"] / h["cells"] / h["rho_bar"]).max() for h in H0.values())
    for i, k in enumerate(A_ROWS):
        h = H0[k]
        picks, ip, idrop = pick_frames(h)
        Sx = h["R"] / h["cells"] / h["rho_bar"]
        a = st.ax_in(fig, ax_x, yb[i] + 0.04, ax_w, m - 0.08)
        a.plot(h["eps"] * 100, Sx, color=st.color(k), lw=1.2, zorder=2)
        for fi in picks[:2]:                                          # the end frame is not shown here
            j = min(fi * h["every"], len(Sx) - 1)
            a.plot(h["eps"][j] * 100, Sx[j], "o", ms=3.4, color=st.color(k), mec="white", mew=0.6, zorder=3)
        a.set_xlim(0, 2.0)
        a.set_ylim(0, smax * 1.12)
        a.set_xticks([0, 1.0, 2.0])
        a.set_yticks([0, 0.1])
        a.tick_params(length=2, pad=1.2)
        if i < nr - 1:
            a.set_xticklabels([])
        else:
            a.set_xticklabels(["0", "1", "2"])
            a.set_xlabel("macro strain (%)", labelpad=1)
        fig_text(fig, 0.0, yb[i] + m / 2, st.label(k).replace("squashed ", "squashed\n"), color=st.color(k),
                 fontweight=BOLD, va="center", ha="left", linespacing=1.05)
        num[k] = dict(peak_step=ip + 1, peak_strain_pct=float(h["eps"][ip] * 100), spec_peak=float(Sx[ip]),
                      half_drop_step=idrop + 1, frames_steps=[min(f * h["every"], len(Sx) - 1) + 1 for f in picks],
                      rho_bar=h["rho_bar"])
        for c, fi in enumerate(picks[:2]):
            damage_map(st.ax_in(fig, x_ev + c * (m + g), yb[i], m, m), h["solid"], h["ed"][fi])
        for c, s in enumerate((1, 2)):
            damage_map(st.ax_in(fig, x_fl + c * (m + g), yb[i], m, m), h["solid"],
                       final_damage("deg000", k, s, h["nelx"], h["nely"]))
    yt = bot + nr * m + (nr - 1) * rg
    fig_text(fig, ax_x - 0.25, yt + 0.04, "specific stress per cell", va="bottom")
    for c, t in enumerate(("peak", "load < ½ peak")):
        fig_text(fig, x_ev + c * (m + g) + m / 2, yt + 0.04, t, fontsize=FS_S, ha="center", va="bottom")
    for c, t in enumerate(("realization 1", "realization 2")):
        fig_text(fig, x_fl + c * (m + g) + m / 2, yt + 0.04, t, fontsize=FS_S, ha="center", va="bottom")
    fig_text(fig, x_ev, yt + 0.22, "load along x, realization 0", fontsize=FS_TITLE, va="bottom")
    fig_text(fig, x_fl, yt + 0.22, "along x, end", fontsize=FS_TITLE, va="bottom")
    damage_colorbar(fig, W - 0.56, 0.14)
    fig_text(fig, x_ev, 0.175, "4 × 4 periodic cells; damage dilated by one element", fontsize=FS_S, va="center")
    NUM["supercell_si"] = dict(rows=[st.label(k) for k in A_ROWS], per_row=num, load_path_ylim=float(smax * 1.12),
                               ylim_from=[st.label(k) for k in A_ROWS_SCALE])
    return save(fig, fig_name, "supercell_damage")


def panel_supercell_ends(fig_name, size_pt=(174.0, 204.0)):
    """main-text Fig. 5d: final damage of realization 0 along x (last frame of the stored history, 2 %) and along y,
    one row per design; tiles, rows and colour bar at the size and spacing of the supercell figure (A_GEOM). Positions
    in pt from the top-left corner of the panel: the two tile columns at x = 61.6 and 117.4 pt, the first row 16.4 pt
    below the top, the row labels 10 pt above the tile centres, the colour bar under the last row."""
    m, g, sep, rg, ax_x, ax_w, top_h = (A_GEOM[k] for k in ("m", "g", "sep", "rg", "ax_x", "ax_w", "top_h"))
    wp, hp = size_pt
    fig = plt.figure(figsize=(wp * PT, hp * PT))
    Hp = hp * PT
    x_ev = ax_x + ax_w + 0.16                          # column positions of the supercell figure (H_A layout) ...
    x_y = x_ev + 5 * m + 3 * g + 2 * sep
    xa, xb = x_ev + 2 * (m + g) - 208 * PT, x_y - 315 * PT   # ... moved left into this panel
    y_top0 = top_h - 16 * PT                            # top of the first tile row below the panel top
    nr = len(A_ROWS)
    num = {}
    for i, k in enumerate(A_ROWS):
        ytop = y_top0 + i * (m + rg)
        yb = Hp - ytop - m
        h = load_hist("deg000", k)
        damage_map(st.ax_in(fig, xa, yb, m, m), h["solid"], h["ed"][-1])
        h9 = load_hist("deg090", k)
        damage_map(st.ax_in(fig, xb, yb, m, m), h9["solid"], final_damage("deg090", k, 0, h9["nelx"], h9["nely"]))
        fig_text(fig, 4 * PT, yb + m / 2 + 10 * PT, st.label(k).replace("squashed ", "squashed\n"), color=st.color(k),
                 fontweight=BOLD, va="center", ha="left", linespacing=1.05)
        num[k] = dict(x_end_step=int(min((h["ed"].shape[0] - 1) * h["every"], len(h["R"]) - 1) + 1),
                      rho_bar=h["rho_bar"])
    fig_text(fig, 62 * PT, Hp - 11 * PT, "along x, end", fontsize=7.5, va="baseline")
    fig_text(fig, 117 * PT, Hp - 11 * PT, "along y, end", fontsize=7.5, va="baseline")
    y_bar = H_A - 0.14 - 14 * PT                        # bottom of the colour bar, from the top (moved up 14 pt)
    damage_colorbar(fig, W - 0.56 - 336 * PT, Hp - y_bar)
    NUM["supercell_ends"] = dict(rows=[st.label(k) for k in A_ROWS], per_row=num,
                                 note="x: last stored frame of the realization-0 history (2 %); y: final damage, "
                                      "realization 0")
    return save(fig, fig_name, "supercell_ends")


# ================================================================== two routes
TX = 0.19


def titles(fig, t1, t2):
    h = fig.get_size_inches()[1]
    fig_text(fig, TX, h - 0.01, t1, fontsize=FS_TITLE, va="top")
    if t2:
        fig_text(fig, 0.0, h - 0.17, t2, fontsize=FS_S, va="top", linespacing=1.1)


AX = (0.46, 0.36, W_BCD - 0.46 - 0.05, H_2 - 0.36 - 0.50)


def ax_box(size, top=0.30):
    """axes box (in) of a panel of `size`: room for a title (top 0.30) or none (top 0.08)"""
    w, h = size
    return (0.46, 0.36, w - 0.46 - 0.05, h - 0.36 - top)


def panel_two_routes(fig_name):
    keys = ["crax_wu_lv", "running_bond"]
    with open(SC / "supercell_rows.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["evaluation_run"] == "supercell_small"]
    curves = np.load(SC / "single_cell_curves.npz")
    eps = np.arange(1, 69) * 0.02 / 68
    fig = plt.figure(figsize=(W_BCD, H_2))
    a = st.ax_in(fig, *AX)
    num = {}
    for k in keys:
        C = np.asarray(curves[k], float) / PHYS_RHO[k]
        Cm = C.mean(0)
        e0, c0 = np.concatenate([[0], eps * 100]), np.concatenate([[0], Cm])
        a.fill_between(e0, 0, c0, color=st.color(k), alpha=0.10, lw=0)
        for c in C:
            a.plot(e0, np.concatenate([[0], c]), color=st.color(k), lw=0.5, alpha=0.45)
        a.plot(e0, c0, color=st.color(k), lw=1.4)
        ip = [int(np.argmax(c)) for c in C]
        e50 = [eps[next((j for j in range(p, 68) if c[j] < 0.5 * c[p]), 67)] / eps[p] for c, p in zip(C, ip)]
        Wk = [float(r["work_per_cell"]) / PHYS_RHO[k] for r in rows if r["design"] == k and r["tiling"] == "1x1"]
        num[k] = dict(n=len(Wk), spec_work_x1e3=float(np.mean(Wk) * 1e3),
                      peak_strain_pct_fields=[float(eps[p] * 100) for p in ip],
                      u50_over_upk_fields=[float(x) for x in e50])
    r, q = num["crax_wu_lv"], num["running_bond"]
    a.set_xlim(0, 2.0)
    a.set_ylim(0, 0.215)
    a.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    a.set_yticks([0, 0.05, 0.10, 0.15])
    a.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    a.tick_params(length=2, pad=1.2)
    a.set_xlabel("macro strain (%)", labelpad=1)
    a.set_ylabel("specific stress", labelpad=1.5)
    rng_ = lambda v, f: f"{f.format(min(v))}–{f.format(max(v))}"
    a.text(0.40, 0.214, f"CRAX-WU-LV: peak at\n{rng_(r['peak_strain_pct_fields'], '{:.2f}')} %, load halves at\n"
           f"{rng_(r['u50_over_upk_fields'], '{:.1f}')}× that strain", fontsize=FS_S, color=st.color("crax_wu_lv"),
           va="top", linespacing=1.05)
    a.text(0.95, 0.157, f"running bond:\npeak at {rng_(q['peak_strain_pct_fields'], '{:.2f}')} %,\nhalves at "
           f"{rng_(q['u50_over_upk_fields'], '{:.2f}')}×", fontsize=FS_S, color=st.color("running_bond"), va="top",
           linespacing=1.05)
    titles(fig, "Same work, two routes",
           f"single cell, load along x, 4 realizations; specific\nwork {r['spec_work_x1e3']:.2f} vs "
           f"{q['spec_work_x1e3']:.2f} $\\times10^{{-3}}$ (shaded)")
    NUM["two_routes"] = num
    return save(fig, fig_name, "two_routes")


# ================================================================== SENT: damage share, toughness swing, coverage gap
def wall_normals(arr):
    """gradient-weighted wall-normal histogram on the 2 x 2 tiling (Gaussian 1.4 px, 36 bins mod pi, 15-deg circular
    smoothing); coverage gap = 1 - min / max"""
    mtx = np.tile(arr.astype(float), (2, 2))
    sm = gaussian_filter(mtx, 1.4, mode="wrap")
    gy, gx = np.gradient(sm)
    ny, nx = mtx.shape
    c = (slice(ny // 4, 3 * ny // 4), slice(nx // 4, 3 * nx // 4))
    gy, gx = gy[c], gx[c]
    mag = np.hypot(gx, gy)
    sel = mag > 0.15 * mag.max()
    th = np.mod(np.arctan2(gy[sel], gx[sel]), np.pi)
    hist, _ = np.histogram(th, bins=36, range=(0, np.pi), weights=mag[sel] ** 2)
    p = hist / hist.sum()
    kern = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2)
    kern /= kern.sum()
    ps = np.convolve(np.tile(p, 3), kern, mode="same")[36:72]
    return float(1 - ps.min() / ps.max()), p


def sent_rows():
    with open(CS_DIR / "sent_rows.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def sent_swings(k, rows):
    """K_Q is proportional to the SENT peak load (one geometry): swing = max / min of the direction-mean peaks"""
    P, Wk = {}, {}
    for r in rows:
        if r["design"] == k and r["seed"] == "424242":
            an = float(r["cell_angle"])
            P.setdefault(an, []).append(float(r["peak_load"]))
            Wk.setdefault(an, []).append(float(r["work"]))
    pm = {an: np.mean(v) for an, v in P.items()}
    wm = {an: np.mean(v) for an, v in Wk.items()}
    return dict(n_angles=len(pm), n_per_angle=sorted({len(v) for v in P.values()}),
                kq_swing=float(max(pm.values()) / min(pm.values())),
                work_swing=float(max(wm.values()) / min(wm.values())),
                kq_min_label=float(min(pm, key=pm.get)), kq_max_label=float(max(pm, key=pm.get)))


def panel_spread_swing(fig_name, size=(4.55, 2.70)):
    """main-text Fig. 5e: share of the damage in the most-damaged cell row (mean +- s.e. over the lattice angles, four
    realizations each) against the SENT toughness swing (max / min angle-mean K_Q). SIMP-KU (no transverse load path,
    swing infinite) is omitted; no panel title."""
    J = json.loads((CS_DIR / "sent_crack_geometry.json").read_text())
    by = {}
    for r in J["deloc"]:
        by.setdefault((r["label"], r["angle"]), []).append(r)
    rows = sent_rows()
    num = {}
    for k in SENT_KEYS:
        angs = sorted(an for (lab, an) in by if lab == k)
        rs = np.array([np.mean([x["row_share"] for x in by[(k, an)]]) for an in angs])
        num[k] = dict(row_share=float(rs.mean()), row_share_se=float(rs.std(ddof=1) / np.sqrt(len(rs))),
                      n_angles_deloc=len(angs), **sent_swings(k, rows))
    fin = [k for k in SENT_KEYS if np.isfinite(num[k]["kq_swing"]) and num[k]["kq_swing"] < 50]
    rho = spearman_exact([num[k]["row_share"] for k in fin], [num[k]["kq_swing"] for k in fin])   # exact p (n = 8)
    num["spearman_row_share_vs_kq_swing"] = dict(rho=rho["rho"], p=rho["p"], n=len(fin), p_method=rho["method"],
                                                 omitted=[st.label(k) for k in SENT_KEYS if k not in fin])
    fig = plt.figure(figsize=size)
    a = st.ax_in(fig, *ax_box(size, top=0.08))
    a.set_yscale("log")
    for k in fin:
        y = num[k]["kq_swing"]
        a.errorbar(num[k]["row_share"], y, xerr=num[k]["row_share_se"], fmt="none", ecolor=st.color(k),
                   elinewidth=0.6, alpha=0.7, zorder=2)
        a.scatter(num[k]["row_share"], y, s=30 if k in CRAX else 20, color=st.color(k), edgecolor="white", lw=0.7,
                  marker=SYMMK[SYM[k]], zorder=3)
    OFF = {"crax_womega": (-10, 0, "right"), "crax_wu_lv": (0, 8, "center"), "crax_wu": (0, 8, "center"),
           "voronoi_foam": (0, 8, "center"), "running_bond": (0, 8, "center"), "squashed_honeycomb": (-11, 0, "right"),
           "regular_hexagon": (8, -3, "left"), "simp_komega": (0, 8, "center"), "simp_ku": (0, 8, "center")}
    for k in fin:
        dx, dy, ha = OFF[k]
        a.annotate(st.label(k), (num[k]["row_share"], num[k]["kq_swing"]), textcoords="offset points",
                   xytext=(dx, dy), fontsize=FS_S, ha=ha, va="center", color=st.color(k),
                   fontweight=BOLD if k in CRAX else "normal", bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.2),
                   zorder=5)
    a.set_xlim(0.38, 0.76)
    a.set_ylim(0.9, 6.0)
    a.set_yticks([1, 2, 3, 5])
    a.set_yticklabels(["1", "2", "3", "5"])
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xticks([0.4, 0.5, 0.6, 0.7])
    a.tick_params(length=2, pad=1.2)
    a.set_xlabel("dominant-row damage share (1, one band)", labelpad=1)
    a.set_ylabel("toughness swing\n(max/min $K_Q$)", labelpad=1.5, linespacing=1.05)
    a.text(0.02, 0.06, f"Spearman $\\rho$ = {rho['rho']:.2f} (n = {len(fin)})".replace("-", "−"),
           transform=a.transAxes, fontsize=FS_S, color=TEXT, ha="left", va="bottom")
    NUM["spread_swing"] = num
    return save(fig, fig_name, "spread_swing")


def panel_isotropy(fig_name, size=(3.47, 2.45)):
    """main-text Fig. 5f: SENT toughness swing against the wall-normal coverage gap of the cell; marker shape =
    point-symmetry class; SIMP-KU (swing infinite) drawn at the top of the axis; no panel title."""
    rows = sent_rows()
    num = {}
    for k in SENT_KEYS:
        gap, _ = wall_normals(np.load(st.DESIGNS / k / "design.npy") > 0.5)
        num[k] = dict(coverage_gap=gap, symmetry=SYM[k], **sent_swings(k, rows))
    fin = [k for k in SENT_KEYS if np.isfinite(num[k]["kq_swing"]) and num[k]["kq_swing"] < 50]
    rho_s = spearman_exact([num[k]["coverage_gap"] for k in fin], [num[k]["kq_swing"] for k in fin])
    rho_w = spearman_exact([num[k]["coverage_gap"] for k in fin], [num[k]["work_swing"] for k in fin])
    num["spearman_gap_vs_kq_swing"] = dict(rho=rho_s["rho"], p=rho_s["p"], n=len(fin), p_method=rho_s["method"])
    num["spearman_gap_vs_work_swing"] = dict(rho=rho_w["rho"], p=rho_w["p"], n=len(fin), p_method=rho_w["method"])
    fig = plt.figure(figsize=size)
    a = st.ax_in(fig, *ax_box(size, top=0.08))
    a.set_yscale("log")
    for k in fin:
        a.scatter(num[k]["coverage_gap"], num[k]["kq_swing"], s=30 if k in CRAX else 20, color=st.color(k),
                  edgecolor="white", lw=0.7, marker=SYMMK[SYM[k]], zorder=3)
    k = "simp_ku"                                                # swing beyond the axis (carries ~no load at 90 deg)
    a.scatter(num[k]["coverage_gap"], 6.4, s=20, color=st.color(k), marker="^", edgecolor="white", lw=0.7, zorder=3)
    OFF = {"crax_womega": (6, 0, "left"), "crax_wu_lv": (-6, -1, "right"), "crax_wu": (-6, 0, "right"),
           "voronoi_foam": (-6, 0, "right"), "running_bond": (-6, 7, "center"), "squashed_honeycomb": (5, 1, "left"),
           "regular_hexagon": (5, -7, "left"), "simp_komega": (-6, 0, "right"), "simp_ku": (-6, 0, "right")}
    for k in SENT_KEYS:
        y = 6.4 if k == "simp_ku" else num[k]["kq_swing"]
        dx, dy, ha = OFF[k]
        lab = st.label(k).replace("squashed ", "squashed\n") if k == "squashed_honeycomb" else st.label(k)
        if k == "simp_ku":
            lab += " (∞)"
        a.annotate(lab, (num[k]["coverage_gap"], y), textcoords="offset points", xytext=(dx, dy), fontsize=FS_S,
                   ha=ha, va="center", color=st.color(k), fontweight=BOLD if k in CRAX else "normal",
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.2), zorder=5)
    a.set_xlim(0.2, 1.05)
    a.set_ylim(1.0, 8.5)
    a.set_yticks([1, 2, 3, 5])
    a.set_yticklabels(["1", "2", "3", "5"])
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1"])
    a.tick_params(length=2, pad=1.2)
    a.set_xlabel("wall-normal coverage gap", labelpad=1)
    a.set_ylabel("toughness swing\n(max/min $K_Q$)", labelpad=1.5, linespacing=1.05)
    a.text(0.22, 7.4, f"Spearman $\\rho$ = {rho_s['rho']:.2f} (n = {len(fin)})", fontsize=FS_S, color=TEXT,
           va="center")
    hs = [Line2D([], [], ls="none", marker=SYMMK[s], ms=4.0, color=MUTE, mec="white", mew=0.5)
          for s in ("none", "2mm", "4mm", "p6m")]
    a.legend(hs, ["no point symmetry", "2mm", "4mm", "6mm (p6m)"], loc="upper left", bbox_to_anchor=(0.0, 0.90),
             fontsize=FS_S, frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2, handlelength=1.0)
    NUM["isotropy"] = num
    return save(fig, fig_name, "isotropy")


# ================================================================== crack paths
E_DESIGNS = ["crax_womega", "squashed_honeycomb", "crax_wu", "running_bond"]   # straight (2) and deflecting (2)
PRINTED = ("crax_womega", "crax_mwomega", "crax_wu", "running_bond", "squashed_honeycomb", "regular_hexagon")


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


CR = [r for r in read_csv(CS_DIR / "compact_tension_crack_paths.csv") if r["regime"] == "printed"]
CA = [r for r in read_csv(CS_DIR / "compact_tension_crack_paths_by_design.csv") if r["regime"] == "printed"]
CSUM = json.loads((CS_DIR / "compact_tension_crack_paths_summary.json").read_text())["statistics"]
PR = read_csv(st.DATA / "printed" / "crack_paths.csv")
reliable = lambda r: r["verdict"] in ("good", "fair")


def fabric_A():
    A = {}
    for r in CA:
        A.setdefault(r["design"], []).append(float(r["A_fabric"]))
    return {k: float(np.mean(v)) for k, v in A.items()}


def panel_ct_deflection(fig_name):
    """SI Fig. S11c: crack deflection in virtual compact-tension specimens against the load direction"""
    A = fabric_A()
    fig = plt.figure(figsize=(W_E, H_3))
    B = st.Box(fig)
    xl, yb, ht = 0.46, 0.36, H_3 - 0.36 - 0.32
    gx = 0.05
    cw = (W_E - xl - 3 * gx - 0.14) / 4
    num = {}
    for j, k in enumerate(E_DESIGNS):
        ax = B.ax(xl + j * (cw + gx), yb, cw, ht)
        rows = sorted([r for r in CA if r["design"] == k], key=lambda r: float(r["phi"]))
        phi = np.array([float(r["phi"]) for r in rows])
        th = np.array([float(r["theta_fit"]) for r in rows])
        sd = np.array([float(r["theta_fit_sd"]) for r in rows])
        al = np.array([float(r["alpha_fabric"]) for r in rows])
        if A[k] > 0.2:
            ok = np.abs(al) <= 65
            ax.plot(phi[ok], al[ok], ls=(0, (2, 1.5)), color=MUTE, lw=0.7, zorder=2)
        ax.axhline(0, color=RULE, lw=0.6, zorder=1)
        ax.errorbar(phi, th, yerr=sd, fmt="o", ms=3.4, color=st.color(k), mec="white", mew=0.35, elinewidth=0.55,
                    capsize=0, zorder=4)
        ax.set_xlim(-12, 162)
        ax.set_ylim(-108, 70)
        ax.set_xticks([0, 60, 120])
        ax.set_yticks([-60, 0, 60] if j == 0 else [])
        ax.spines["left"].set_bounds(-60, 60)
        if j > 0:
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("deflection $\\theta$ (°)", labelpad=1.5)
        ax.set_title(st.label(k).replace("squashed ", "squashed\n"), fontsize=FS, color=st.color(k), pad=2.5,
                     loc="left", fontweight=BOLD if k.startswith("crax") else "normal")
        s = CSUM["phi_dependence"][f"printed/{k}"]["theta_fit"]
        pv = s["p_anova"]
        ptxt = "p < 0.001" if pv < 0.001 else f"p = {pv:.2f}"
        ax.text(0.03, 0.02, f"$\\eta$² = {s['eta2']:.2f}\n{ptxt}", transform=ax.transAxes, fontsize=FS_S,
                color=TEXT, va="bottom", ha="left", linespacing=1.0)
        num[k] = dict(phi=phi.tolist(), theta=th.tolist(), sd=sd.tolist(), alpha=al.tolist(), **s)
    B.text(xl + (4 * cw + 3 * gx) / 2, 0.025, "load direction $\\phi$ (°)", color=TEXT, ha="center", va="bottom")
    NUM["ct_deflection"] = num
    return save(fig, fig_name, "ct_deflection")


def panel_theta_vs_A(fig_name, size=(3.47, 2.45)):
    """main-text Fig. 5g: mean |theta| against the fabric anisotropy A, virtual (filled) and printed (open); one
    two-line Spearman label, no direct labels and no colour legend (the key, Fig. 5a, identifies the designs)"""
    A = fabric_A()
    wf, hf = size
    fig = plt.figure(figsize=size)
    B = st.Box(fig)
    ax = B.ax(0.42, 0.36, wf - 0.42 - 0.04, hf - 0.36 - 0.10)
    ct_abs, pr_abs = {}, {}
    for r in CR:
        if r["theta_fit"] not in ("", "nan"):
            ct_abs.setdefault(r["design"], []).append(abs(float(r["theta_fit"])))
    for r in PR:
        if r["design"] in PRINTED and reliable(r):
            pr_abs.setdefault(r["design"], []).append(abs(float(r["angle_deg"])))
    num = {"ct": {}, "printed": {}}
    for k in A:
        v = np.array(ct_abs[k])
        ax.errorbar(A[k], v.mean(), yerr=v.std(ddof=1) / math.sqrt(len(v)), fmt="o", ms=4.0, color=st.color(k),
                    mec="white", mew=0.4, elinewidth=0.6, capsize=0, zorder=4)
        num["ct"][k] = dict(A=A[k], mean_abs=float(v.mean()), n=len(v))
        if k in pr_abs:
            u = np.array(pr_abs[k])
            ax.errorbar(A[k] + 0.012, u.mean(), yerr=(u.std(ddof=1) / math.sqrt(len(u)) if len(u) > 1 else 0),
                        fmt="o", ms=4.0, mfc="white", mec=st.color(k), mew=0.8, ecolor=st.color(k), elinewidth=0.6,
                        capsize=0, zorder=3)
            num["printed"][k] = dict(A=A[k], mean_abs=float(u.mean()), n=len(u))
    ax.set_xlim(-0.03, 0.60)
    ax.set_ylim(0, 72)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xticklabels(["0", "0.2", "0.4"])
    ax.set_yticks([0, 20, 40, 60])
    ax.spines["left"].set_bounds(0, 62)
    ax.set_xlabel("fabric anisotropy $A$", labelpad=1.5)
    ax.set_ylabel("mean $|\\theta|$ (°)", labelpad=1.5)
    allp = list(pr_abs)
    sp = lambda ns, D: spearman_exact([A[n] for n in ns], [np.mean(D[n]) for n in ns])    # exact p (5 to 7 designs)
    r_c, r_p = sp(list(A), ct_abs), sp(allp, pr_abs)
    r_p2 = sp([n for n in allp if len(pr_abs[n]) > 1], pr_abs)    # without designs with a single characterized specimen
    hk = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc=MUTE, mec="white", mew=0.5),
          Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=MUTE, mew=1.0)]
    ax.legend(hk, [f"virtual, $\\rho$ = {r_c['rho']:.2f}", f"printed, $\\rho$ = {r_p['rho']:.2f}"],
              loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=FS_S, frameon=False, handletextpad=0.25,
              borderaxespad=0.1, labelspacing=0.25, handlelength=0.9)   # filled / open key; n and p: caption
    num["spearman"] = dict(virtual=r_c, printed=r_p, printed_more_than_one_specimen=r_p2)
    NUM["theta_vs_A"] = num
    return save(fig, fig_name, "theta_vs_A")


if __name__ == "__main__":
    print("fig6_mechanisms.py is a module since 2026-11-09 (former Fig. 6 merged into Fig. 5): run "
          "fig5_motifs_failure.py (main-text Fig. 5) and si_fig11_mechanisms.py (SI Fig. S11)")
