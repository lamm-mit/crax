#!/usr/bin/env python3
"""Fig. 6, how the designs fail: (a) damage evolution on 4 x 4 periodic supercells, (b) the same work by two routes,
(c) crack delocalization in virtual SENT specimens, (d) isotropy without point symmetry, (e) crack deflection in
virtual compact-tension specimens against the load direction, (f) mean deflection against the fabric anisotropy of
the cell, virtual and printed, (g) specific work per cell against supercell size.

Data:
  a  data/scale_transfer/supercell_4x4_damage/ (history of realization 0 along x and y; final damage of realizations
     0-3), stored element and nodal arrays x-major (index = ix * nely + iy), transposed to (nely, nelx) here
  b  data/scale_transfer/single_cell_curves.npz, supercell_rows.csv (evaluation run supercell_small)
  c  data/cracked_specimens/sent_crack_geometry.json ("deloc")
  d  designs/<key>/design.npy (wall-normal histogram computed here), data/cracked_specimens/sent_rows.csv
  e  data/cracked_specimens/compact_tension_crack_paths_by_design.csv, compact_tension_crack_paths_summary.json
  f  data/cracked_specimens/compact_tension_crack_paths.csv, data/printed/crack_paths.csv
  g  data/scale_transfer/scale_ladder.csv

Output: out/fig6_mechanisms.pdf / .png; numbers in out/fig6_mechanisms_numbers.json.
"""
import csv
import json
import math

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.stats import spearmanr

import style as st

NAME = "fig6_mechanisms"
RC = {"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4,
      "ytick.major.size": 2.4, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "lines.solid_capstyle": "butt"}
FS, FS_S, FS_TITLE = st.BODY, st.SMALL, st.TITLE
TEXT, SOFT, MUTE, RULE = st.TEXT, st.SOFT, st.MUTE, st.RULE
DAMAGE, WALLS = st.DAMAGE, st.WALLS
BOLD = "bold"
W = st.FULL_W
NUM = {}
SC = st.DATA / "scale_transfer"
CS_DIR = st.DATA / "cracked_specimens"
CRAX = ("crax_womega", "crax_wu_lv", "crax_wu")
SYM = {"crax_womega": "none", "crax_wu_lv": "none", "crax_wu": "none", "voronoi_foam": "none",
       "running_bond": "2mm", "squashed_honeycomb": "2mm", "simp_ku": "2mm", "simp_komega": "4mm",
       "regular_hexagon": "p6m"}                                    # point-symmetry class (marker shape in c, d)
SYMMK = {"none": "o", "2mm": "^", "4mm": "s", "p6m": "h"}
PHYS_RHO = {"crax_wu_lv": 0.368, "running_bond": 0.384}             # physical solid fraction at beta 1024

# ------------------------------------------------------------------ layout (in)
A_GEOM = dict(m=0.64, g=0.042, sep=0.15, rg=0.085, ax_x=1.02, ax_w=1.20, bot=0.38, top_h=0.45)
H_A = A_GEOM["bot"] + 3 * A_GEOM["m"] + 2 * A_GEOM["rg"] + A_GEOM["top_h"]
H_2 = 2.00
H_3 = 2.00
GAP = 0.10
W_BCD = 5.7 / 2.54
W_E, W_F = 2.92, 1.68
W_G = W - W_E - W_F - 0.04
H_L = 0.46                                          # shared f / g legend strip
A_ROWS = ["crax_wu", "running_bond", "squashed_honeycomb"]
A_ROWS_SCALE = ["crax_womega", "crax_wu", "running_bond", "squashed_honeycomb"]   # load-path y range over these


def fig_text(fig, x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    kw.setdefault("color", TEXT)
    return st.text_in(fig, x, y, s, **kw)


def save(fig, panel):
    return st.save_panel(fig, NAME, panel, pdf_dpi=600)


# ================================================================== a: 4 x 4 damage evolution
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


def panel_a():
    m, g, sep, rg, ax_x, ax_w = (A_GEOM[k] for k in ("m", "g", "sep", "rg", "ax_x", "ax_w"))
    x_ev = ax_x + ax_w + 0.16
    x_fl = x_ev + 3 * m + 2 * g + sep
    x_y = x_fl + 2 * m + g + sep
    bot = A_GEOM["bot"]
    nr = len(A_ROWS)
    fig = plt.figure(figsize=(W, H_A))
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
        for fi in picks:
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
        for c, fi in enumerate(picks):
            damage_map(st.ax_in(fig, x_ev + c * (m + g), yb[i], m, m), h["solid"], h["ed"][fi])
        for c, s in enumerate((1, 2)):
            damage_map(st.ax_in(fig, x_fl + c * (m + g), yb[i], m, m), h["solid"],
                       final_damage("deg000", k, s, h["nelx"], h["nely"]))
        h9 = load_hist("deg090", k)
        damage_map(st.ax_in(fig, x_y, yb[i], m, m), h9["solid"], final_damage("deg090", k, 0, h9["nelx"], h9["nely"]))
    yt = bot + nr * m + (nr - 1) * rg
    fig_text(fig, ax_x - 0.25, yt + 0.04, "specific stress per cell", va="bottom")
    for c, t in enumerate(("peak", "load < ½ peak", "end (2 %)")):
        fig_text(fig, x_ev + c * (m + g) + m / 2, yt + 0.04, t, fontsize=FS_S, ha="center", va="bottom")
    for c, t in enumerate(("realization 1", "realization 2")):
        fig_text(fig, x_fl + c * (m + g) + m / 2, yt + 0.04, t, fontsize=FS_S, ha="center", va="bottom")
    fig_text(fig, x_y + m / 2, yt + 0.04, "realization 0", fontsize=FS_S, ha="center", va="bottom")
    fig_text(fig, x_ev, yt + 0.22, "load along x, realization 0", fontsize=FS_TITLE, va="bottom")
    fig_text(fig, x_fl, yt + 0.22, "along x, end", fontsize=FS_TITLE, va="bottom")
    fig_text(fig, x_y, yt + 0.22, "along y, end", fontsize=FS_TITLE, va="bottom")
    ca = st.ax_in(fig, W - 0.56, 0.14, 0.50, 0.07)
    ca.imshow(np.linspace(0, 1, 256)[None, :].repeat(2, 0), cmap=DAMAGE, aspect="auto", extent=[0, 1, 0, 1])
    ca.set_yticks([])
    ca.set_xticks([0, 1])
    ca.tick_params(length=1.5, pad=1)
    for sp in ca.spines.values():
        sp.set_visible(False)
    fig_text(fig, W - 0.62, 0.175, "damage", ha="right", va="center")
    fig_text(fig, x_ev, 0.175, "4 × 4 periodic cells; damage dilated by one element", fontsize=FS_S, va="center")
    NUM["a"] = dict(rows=[st.label(k) for k in A_ROWS], per_row=num, load_path_ylim=float(smax * 1.12))
    return save(fig, "a_supercell_damage")


# ================================================================== b, c, d
AX = (0.46, 0.36, W_BCD - 0.46 - 0.05, H_2 - 0.36 - 0.50)
TX = 0.19


def titles(fig, t1, t2):
    fig_text(fig, TX, H_2 - 0.01, t1, fontsize=FS_TITLE, va="top")
    fig_text(fig, 0.0, H_2 - 0.17, t2, fontsize=FS_S, va="top", linespacing=1.1)


def panel_b():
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
    NUM["b"] = num
    return save(fig, "b_two_routes")


def panel_c():
    J = json.loads((CS_DIR / "sent_crack_geometry.json").read_text())
    by, src = {}, {}
    for r in J["deloc"]:
        by.setdefault((r["label"], r["angle"]), []).append(r)
        src[r["label"]] = r["source_label"]
    labs = sorted({r["label"] for r in J["deloc"]}, key=lambda k: src[k])   # drawing order of the original
    num = {}
    fig = plt.figure(figsize=(W_BCD, H_2))
    a = st.ax_in(fig, *AX)
    for k in labs:
        angs = sorted(an for (lab, an) in by if lab == k)
        rs = np.array([np.mean([x["row_share"] for x in by[(k, an)]]) for an in angs])
        ch = np.array([np.mean([x["cells_hit"] for x in by[(k, an)]]) for an in angs])
        num[k] = dict(n_angles=len(angs), row_share=float(rs.mean()), cells_hit=float(ch.mean()))
        big = k in CRAX
        a.errorbar(rs.mean(), ch.mean(), xerr=rs.std(ddof=1) / np.sqrt(len(rs)),
                   yerr=ch.std(ddof=1) / np.sqrt(len(ch)), fmt="none", ecolor=st.color(k), elinewidth=0.6, alpha=0.7,
                   zorder=2)
        a.scatter(rs.mean(), ch.mean(), s=30 if big else 18, color=st.color(k), edgecolor="white", lw=0.7, zorder=3,
                  marker=SYMMK[SYM[k]])
    OFF = {"crax_wu_lv": (6, -1, "left"), "crax_wu": (6, 4.5, "left"), "running_bond": (-6, 1, "right"),
           "crax_womega": (0, 8, "center"), "voronoi_foam": (0, -8, "center"), "regular_hexagon": (2, 7, "center"),
           "squashed_honeycomb": (-14, -8.5, "center"), "simp_komega": (-6, -1, "right"), "simp_ku": (-6, 0, "right")}
    for k in labs:
        dx, dy, ha = OFF[k]
        a.annotate(st.label(k), (num[k]["row_share"], num[k]["cells_hit"]), textcoords="offset points",
                   xytext=(dx, dy), fontsize=FS_S, ha=ha, va="center", color=st.color(k),
                   fontweight=BOLD if k in CRAX else "normal",
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.2), zorder=5)
    a.set_xlim(0.36, 0.78)
    a.set_ylim(0.19, 0.45)
    a.set_xticks([0.4, 0.5, 0.6, 0.7])
    a.set_yticks([0.2, 0.3, 0.4])
    a.tick_params(length=2, pad=1.2)
    a.set_xlabel("dominant-row damage share", labelpad=1)
    a.set_ylabel("fraction of cells damaged", labelpad=1.5)
    n11 = sorted(st.label(k) for k in labs if num[k]["n_angles"] != 12)
    assert all(num[k]["n_angles"] == 11 for k in labs if num[k]["n_angles"] != 12), num
    titles(fig, "Crack delocalization (virtual SENT)",
           f"mean ± s.e. over 12 lattice angles × 4 realizations\n({' and '.join(n11)}: 11 angles)")
    NUM["c"] = num
    return save(fig, "c_delocalization")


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


def panel_d():
    keys = ["crax_womega", "crax_wu_lv", "crax_wu", "voronoi_foam", "running_bond", "squashed_honeycomb",
            "regular_hexagon", "simp_komega", "simp_ku"]
    with open(CS_DIR / "sent_rows.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    num = {}
    for k in keys:
        gap, _ = wall_normals(np.load(st.DESIGNS / k / "design.npy") > 0.5)
        num[k] = dict(coverage_gap=gap, symmetry=SYM[k], **sent_swings(k, rows))
    fin = [k for k in keys if np.isfinite(num[k]["kq_swing"]) and num[k]["kq_swing"] < 50]
    rho_s = spearmanr([num[k]["coverage_gap"] for k in fin], [num[k]["kq_swing"] for k in fin])
    num["spearman_gap_vs_kq_swing"] = dict(rho=float(rho_s.statistic), p=float(rho_s.pvalue), n=len(fin))
    fig = plt.figure(figsize=(W_BCD, H_2))
    a = st.ax_in(fig, *AX)
    a.set_yscale("log")
    for k in fin:
        a.scatter(num[k]["coverage_gap"], num[k]["kq_swing"], s=30 if k in CRAX else 20, color=st.color(k),
                  edgecolor="white", lw=0.7, marker=SYMMK[SYM[k]], zorder=3)
    k = "simp_ku"                                                # swing beyond the axis (carries ~no load at 90 deg)
    a.scatter(num[k]["coverage_gap"], 6.4, s=20, color=st.color(k), marker="^", edgecolor="white", lw=0.7, zorder=3)
    OFF = {"crax_womega": (6, 0, "left"), "crax_wu_lv": (-6, -1, "right"), "crax_wu": (-6, 0, "right"),
           "voronoi_foam": (-6, 0, "right"), "running_bond": (-6, 7, "center"), "squashed_honeycomb": (5, 1, "left"),
           "regular_hexagon": (5, -7, "left"), "simp_komega": (-6, 0, "right"), "simp_ku": (-6, 0, "right")}
    for k in keys:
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
    a.text(0.22, 7.4, f"Spearman $\\rho$ = {rho_s.statistic:.2f} (n = {len(fin)})", fontsize=FS_S, color=TEXT,
           va="center")
    hs = [Line2D([], [], ls="none", marker=SYMMK[s], ms=4.0, color=MUTE, mec="white", mew=0.5)
          for s in ("none", "2mm", "4mm", "p6m")]
    a.legend(hs, ["no point symmetry", "2mm", "4mm", "6mm (p6m)"], loc="upper left", bbox_to_anchor=(0.0, 0.90),
             fontsize=FS_S, frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2, handlelength=1.0)
    n11 = sorted(st.label(k) for k in fin if num[k]["n_angles"] != 12)
    titles(fig, "Isotropy without symmetry",
           f"SENT, 12 lattice angles ({' and '.join(n11)}: 11);\ngap 0 = walls in all directions")
    NUM["d"] = num
    return save(fig, "d_isotropy")


# ================================================================== e, f: crack paths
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


def panel_e():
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
    NUM["e"] = num
    return save(fig, "e_ct_deflection")


def panel_f():
    A = fabric_A()
    fig = plt.figure(figsize=(W_F, H_3))
    B = st.Box(fig)
    ax = B.ax(0.42, 0.36, W_F - 0.42 - 0.04, H_3 - 0.36 - 0.10)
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
    ax.text(A["crax_mwomega"] + 0.006, 4.0, "CRAX-MWΩ", fontsize=FS_S, color=st.color("crax_mwomega"), ha="center",
            va="center", fontweight=BOLD)                         # direct label: the only design without a bar in g
    ax.set_xlim(-0.03, 0.60)
    ax.set_ylim(0, 93)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xticklabels(["0", "0.2", "0.4"])
    ax.set_yticks([0, 20, 40, 60])
    ax.spines["left"].set_bounds(0, 62)
    ax.set_xlabel("fabric anisotropy $A$", labelpad=1.5)
    ax.set_ylabel("mean $|\\theta|$ (°)", labelpad=1.5)
    allp = list(pr_abs)
    sp = lambda ns, D: spearmanr([A[n] for n in ns], [np.mean(D[n]) for n in ns])
    r_c, r_p = sp(list(A), ct_abs), sp(allp, pr_abs)
    pfmt = lambda p: f"p = {p:.1g}" if p >= 0.001 else "p < 0.001"
    ax.text(0.02, 0.995, f"Spearman $\\rho$ with $A$:\nvirtual (filled, {len(A)} designs)\n"
            f"$\\rho$ = {r_c.statistic:.2f}, {pfmt(r_c.pvalue)}\nprinted (open, {len(allp)} designs)\n"
            f"$\\rho$ = {r_p.statistic:.2f}, {pfmt(r_p.pvalue)}", transform=ax.transAxes, fontsize=FS_S,
            color=TEXT, ha="left", va="top", linespacing=1.05)
    num["spearman"] = dict(virtual=dict(rho=float(r_c.statistic), p=float(r_c.pvalue), n=len(A)),
                           printed=dict(rho=float(r_p.statistic), p=float(r_p.pvalue), n=len(allp)))
    NUM["f"] = num
    return save(fig, "f_theta_vs_A")


# ================================================================== g: size ladder + shared legend
LADDER_EXCLUDE = {"crax_womega"}                     # compared on the 12-direction rose only
BAR_ORDER = ["crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon", "simp_komega",
             "simp_ku"]
LEG_ORDER = ["crax_womega", "crax_mwomega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb",
             "regular_hexagon", "simp_komega", "simp_ku"]
SIZES = [1, 2, 4, 8, 16]


def ladder_rows():
    seen = {}
    for r in read_csv(SC / "scale_ladder.csv"):
        if r["design"] in BAR_ORDER and r["design"] not in LADDER_EXCLUDE:
            seen.setdefault(r["design"], []).append(r)
    return seen


G_LABEL = {}                                          # one line per design name
G_YMAX = 1.20                                         # headroom above the bars for the label column


def label_bars(fig, ax, keys, ends, bars, bw):
    """direct labels in the design colours (several designs are close in colour): a column of names, right-aligned
    left of the 16 x 16 group and stacked upwards from just above the bars beneath it, the left-most bar's design at
    the bottom, so the thin leaders from each name to the top of the design's 16 x 16 bar (error bar included) do
    not cross. Every label is checked to clear the other labels, the bars and the axes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    x_text = len(SIZES) - 1 - 0.84 / 2 - 0.10            # just left of the 16 x 16 group
    y, boxes = 0.0, []
    for k in sorted(keys, key=lambda q: ends[q][0]):
        t = ax.text(x_text, y, G_LABEL.get(k, st.label(k)), ha="right", va="bottom", fontsize=FS, color=st.color(k),
                    zorder=6, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        bb = t.get_window_extent(rend).transformed(inv)
        under = [top for x, top in bars if bb.x0 - bw / 2 < x < bb.x1 + bw / 2]
        y = max([y] + [top + 0.03 for top in under])      # lift the label clear of the bars beneath it
        t.set_y(y)
        bb = t.get_window_extent(rend).transformed(inv)
        xb, yb_ = ends[k]
        ax.plot([x_text + 0.03, xb], [(bb.y0 + bb.y1) / 2, yb_ + 0.012], color=st.color(k), lw=0.5,
                solid_capstyle="butt", zorder=5)
        boxes.append(bb)
        y = bb.y1 + 0.004
    for i, bb in enumerate(boxes):                        # labels clear each other, every bar below them, the axes
        assert bb.x0 > ax.get_xlim()[0] and bb.y1 < ax.get_ylim()[1], bb
        assert all(bb.y0 > top + 0.01 for x, top in bars if bb.x0 - bw / 2 < x < bb.x1 + bw / 2), (i, bb)
        assert all(bb.y1 <= o.y0 + 1e-9 for o in boxes[i + 1:]), (i, bb)


def panel_g():
    seen = ladder_rows()
    keys = [k for k in BAR_ORDER if k in seen]
    fig = plt.figure(figsize=(W_G, H_3))
    B = st.Box(fig)
    ax = B.ax(0.50, 0.36, W_G - 0.50 - 0.04, H_3 - 0.36 - 0.10)
    nb = len(keys)
    gw = 0.84
    bw = gw / nb
    num = {}
    ends, bars = {}, []                                  # right-most bar of each design; every bar: (x, top of error bar)
    for j, k in enumerate(keys):
        by = {int(round(math.sqrt(int(r["cells"])))): r for r in seen[k]}
        for i, n in enumerate(SIZES):
            x = i - gw / 2 + (j + 0.5) * bw
            if n not in by:
                continue
            v, e = float(by[n]["spec_work_per_cell_x1e3"]), float(by[n]["se_work"])
            ax.bar(x, v, width=bw * 0.92, color=st.color(k), lw=0, zorder=2)
            ax.errorbar(x, v, yerr=e, fmt="none", ecolor=TEXT, elinewidth=0.6, capsize=0, zorder=3)
            ends[k] = (x, v + e)
            bars.append((x, v + e))
        num[st.label(k)] = dict(n=sorted(by), spec_work_per_cell_x1e3=[float(by[n]["spec_work_per_cell_x1e3"])
                                                                       for n in sorted(by)],
                                se=[float(by[n]["se_work"]) for n in sorted(by)])
    for i in range(len(SIZES) - 1):
        ax.axvline(i + 0.5, color=RULE, lw=0.6, zorder=0)
    ax.set_xlim(-0.5, len(SIZES) - 0.5)
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels([f"{n}×{n}" for n in SIZES])
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_ylim(0, G_YMAX)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("supercell (cells)", labelpad=1.5)
    ax.set_ylabel("specific work per cell\n(×10$^{-3}$)", labelpad=1.5, linespacing=1.05)
    label_bars(fig, ax, keys, ends, bars, bw)
    NUM["g"] = num
    return save(fig, "g_size_ladder")


def panel_fg_legend():
    """one colour key for f and g: circles in f (filled virtual, open printed), bars in g"""
    from matplotlib.patches import Patch
    seen = ladder_rows()
    A = fabric_A()
    keys = [k for k in LEG_ORDER if k in seen or k in A]
    fig = plt.figure(figsize=(W - W_E - 0.02, H_L))
    hs = [Patch(facecolor=st.color(k), edgecolor="none") for k in keys]
    fig.legend(hs, [st.label(k) for k in keys], loc="upper left", bbox_to_anchor=(0.06 / (W - W_E), 1.0), ncol=3,
               fontsize=FS, frameon=False, handlelength=1.2, handleheight=0.9, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.25, borderaxespad=0.0, borderpad=0.0)
    return save(fig, "fg_legend")


def main():
    st.apply(RC)
    pa = panel_a()
    pb, pc, pd_ = panel_b(), panel_c(), panel_d()
    pe, pf, pl, pg = panel_e(), panel_f(), panel_fg_legend(), panel_g()
    y2 = H_A + GAP
    y3 = y2 + H_2 + GAP
    H = y3 + H_3 + H_L
    gx2 = (W - 3 * W_BCD) / 2
    xs3 = [0.0, W_E + 0.02, W_E + W_F + 0.04]
    items = [(pa, 0.0, 0.0), (pb, 0.0, y2), (pc, W_BCD + gx2, y2), (pd_, 2 * (W_BCD + gx2), y2),
             (pe, xs3[0], y3 + H_L / 2), (pf, xs3[1], y3), (pg, xs3[2], y3), (pl, W_E + 0.02, y3 + H_3)]
    letters = [("a", 0.0, 0.0), ("b", 0.0, y2), ("c", W_BCD + gx2, y2), ("d", 2 * (W_BCD + gx2), y2),
               ("e", xs3[0], y3), ("f", xs3[1], y3), ("g", xs3[2], y3)]
    st.compose(NAME, items, (W, H), letters)
    st.write_numbers(NAME, NUM)


if __name__ == "__main__":
    main()
