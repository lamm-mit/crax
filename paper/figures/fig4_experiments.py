#!/usr/bin/env python3
"""Fig. 4, tensile tests of printed lattices: (a) the dogbone and last video frames at fracture with the crack faces,
(b) specific stress against gauge strain, (c) specific peak stress and work along the optimization direction of
CRAX-WU, (d) printed crack angle against load direction, (e) direction profiles of specific peak stress and work,
(f) rose mean and weakest direction, (g) printed direction dependence D in 3D with the simulated positions.

Data (outputs of experiments/printed, inputs from data/printed):
  experiments/printed/results/values.csv              per-test specific values, solid fraction, selections, test day
  experiments/printed/results/statistics.json         design means and intervals, day model, direction profiles, ratios
  experiments/printed/results/gauge_strain_curves.npz every load record on the video gauge strain
  experiments/printed/results/direction_dependence.json  printed D (panel g), via fig3_direction.d_print
  data/printed/specimen_masks.npz                     as-printed dogbone mask (a)
  data/printed/video_final_frame_crops*.npz           last video frames with the two fragment faces (a)
  data/printed/crack_paths.csv, crack_paths_summary.json  crack angles and verdicts (a, d)
  data/directional/... (via fig3_direction)           simulated D (panel g)

Output: out/fig4_experiments.pdf / .png; numbers in out/fig4_experiments_numbers.json.
"""
import csv
import json
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from scipy import stats

import fig3_direction as F3
import style as st

NAME = "fig4_experiments"
RC = {"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4,
      "ytick.major.size": 2.4, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "lines.solid_capstyle": "butt"}
FS, FS_S = st.BODY, st.SMALL
TEXT, SOFT, MUTE, RULE, PAPER, CRACK = st.TEXT, st.SOFT, st.MUTE, st.RULE, st.PAPER, st.CRACK
BOLD = "bold"
W = st.FULL_W
PHI = "$\\phi$"
NUM = {}
L_GRIP, A0, RHO = 115.0, 41.6, 1.195          # free length (mm), gross gauge section 13 x 3.2 (mm2), resin density
USE = {"spec_sigma": "use_peak", "spec_W": "use_work"}
RELIABLE = ("good", "fair")

# ------------------------------------------------------------------ geometry (in)
H_A, H_2, H_3, H_4 = 1.40, 2.44, 2.05, 3.00    # rows: frames | b c d | e | f g (row 2: 2.14 -> 2.44 for the CRAX-WΩ row)
H_2D = 2.14                                     # panel d keeps its size (top-aligned in row 2)
GAP = 0.08
G3D_SIZE = (8.5 / 2.54, 7.0 / 2.54)             # the 3D panel g
W_DOG = 0.98
W_B, W_C = 1.80, 2.10
W_D = W - W_B - W_C - 2 * 0.06
W_E = W


# ------------------------------------------------------------------ data
def read_tests():
    out = []
    with open(st.PRINTED / "values.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            for k in ("peak_N", "sigma_MPa", "spec_sigma", "spec_W", "phi_solid"):
                r[k] = float(r[k])
            r["angle"] = int(r["raster_angle"]) if r["raster_angle"] != "" else None
            for k in ("use_peak", "use_work"):
                r[k] = r[k] == "True"
            r["two_load"] = r["reloaded_after_slip"] == "True"
            out.append(r)
    return out


TESTS = read_tests()
STATS = json.loads((st.PRINTED / "statistics.json").read_text())
P = STATS["primary"]
CURVES = np.load(st.PRINTED / "gauge_strain_curves.npz")
with open(st.DATA / "printed" / "crack_paths.csv", newline="") as _fh:
    PR = list(csv.DictReader(_fh))
PS = json.loads((st.DATA / "printed" / "crack_paths_summary.json").read_text())


def design_stats(m, code):
    return P["design"][m][code]


def profile(m, code):
    return P["profiles"][m][code]["raw"]


def phi_of(code, L):
    """cell-frame load direction of a printed specimen (deg): phi = (L - 90) mod 180"""
    return (L - 90) % 180


def phi_red(code, phi):
    """phi reduced to the fundamental range of the lattice symmetry (hc: mirror, 0-90; hex: 60 deg + mirror, 0-30)"""
    if code == "squashed_honeycomb":
        return min(phi, 180 - phi)
    if code == "regular_hexagon":
        return min(phi % 60, 60 - phi % 60)
    return phi


def phi_txt(code, phi):
    r = phi_red(code, phi)
    return f"{PHI} {phi}°" if r == phi else f"{PHI} {phi}° $\\!\\equiv\\!$ {r}°"


def curve(test):
    a = CURVES[test]
    return a[:, 1] - a[0, 1], a[:, 2]


def trim(u, F):
    """cut the record after the failure point (force stays below 10 % of the peak to the end)"""
    ip = int(np.argmax(F))
    below = F < 0.10 * F.max()
    tail_ok = np.flip(np.cumprod(np.flip(below[ip:]).astype(int))).astype(bool)
    idx = np.flatnonzero(tail_ok)
    end = ip + int(idx[0]) + 1 if idx.size else len(F)
    return u[:min(end + 1, len(u))], F[:min(end + 1, len(F))]


def group(code, L):
    return [t for t in TESTS if t["design"] == code and (L is None or t["angle"] == L)]


def representative(ts):
    """replicate closest to the group median of specific peak and work (log scale)"""
    c = [t for t in ts if t["use_work"]]
    ls, lw = np.log([t["spec_sigma"] for t in c]), np.log([t["spec_W"] for t in c])
    sd_s, sd_w = max(ls.std(), 1e-6), max(lw.std(), 1e-6)
    return c[int(np.argmin(((ls - np.median(ls)) / sd_s) ** 2 + ((lw - np.median(lw)) / sd_w) ** 2))]


def cell_ci(m, code, L):
    """mean and raw pooled-t 95 % CI of one design-direction cell from the lattice day model"""
    D = design_stats(m, code)
    i = D["raster_angles"].index(L)
    n, mu = D["n_per_direction"][i], D["direction_means"][i]
    if code == "solid_vertical":
        return mu, tuple(D["ci95"]), n
    dm = P["day_model"][m]
    h = stats.t.ppf(0.975, dm["dof"]) * dm["s"] / math.sqrt(n)
    return mu, (mu * math.exp(-h), mu * math.exp(h)), n


def expanded(code, L):
    """half-rose positions of a printed direction and whether each is the printed direction or a symmetry copy"""
    p = (L - 90) % 180
    if code in ("crax_womega", "crax_mwomega"):
        return [(p, True)]
    if code == "squashed_honeycomb":
        out = [(p, True)]
        if (180 - p) % 180 != p:
            out.append(((180 - p) % 180, False))
        return out
    f = phi_red("regular_hexagon", p)
    return [(ph, ph == p) for ph in range(0, 180, 15) if phi_red("regular_hexagon", ph) == f]


def tcol(code):
    return st.color(code)


def name2(code):
    """full design name; the two long canonical names on two lines"""
    return st.label(code).replace("squashed ", "squashed\n").replace("regular ", "regular\n")


def marker_handles(items):
    hs = []
    for kind, lab in items:
        if kind == "mean":
            hs.append(Line2D([], [], ls="-", lw=1.0, color=SOFT, marker="o", ms=5.2, mfc=SOFT, mec="white", mew=0.6,
                             label=lab))
        elif kind == "rep":
            hs.append(Line2D([], [], ls="", marker="o", ms=2.8, mfc=MUTE, mec="none", label=lab))
        elif kind == "worst":
            hs.append(Line2D([], [], ls="-", lw=1.0, color=SOFT, marker="D", ms=4.4, mfc="white", mec=SOFT, mew=0.9,
                             label=lab))
    return hs


def save(fig, panel):
    return st.save_panel(fig, NAME, panel, pdf_dpi=600)


# ================================================================== a: dogbone
def panel_a_dogbone():
    M = np.load(st.DATA / "printed" / "specimen_masks.npz")
    fig = plt.figure(figsize=(W_DOG, H_A))
    B = st.Box(fig)
    Hd = H_A - 0.36
    wd = Hd * 19.0 / 165.0
    xd, yd = 0.30, 0.18
    a = B.ax(xd, yd, wd, Hd)
    img = np.where(M["outline_full4"] > 0.01, M["crax_womega_90_full4"], np.nan)
    cmap = LinearSegmentedColormap.from_list("crax_womega", ["#ffffff", st.color("crax_womega")])
    a.imshow(img, cmap=cmap, vmin=0, vmax=1,
             origin="lower", extent=(-9.5, 9.5, 0, 165), interpolation="antialiased", aspect="auto")
    a.set_xlim(-9.5, 9.5)
    a.set_ylim(0, 165)
    a.axis("off")
    for yy in (25, 140):                                                    # clamp-zone boundaries
        a.plot([-12.5, 12.5], [yy, yy], color=MUTE, lw=0.5, ls=(0, (2, 1.5)), clip_on=False)
    kw = dict(arrowstyle="-|>,head_length=3.0,head_width=1.7", color=TEXT, lw=0.8, shrinkA=0, shrinkB=0)
    a.add_patch(FancyArrowPatch((0, 166), (0, 184), clip_on=False, **kw))
    a.add_patch(FancyArrowPatch((0, -1), (0, -19), clip_on=False, **kw))
    a.text(4.0, 179, "F", fontsize=FS, color=TEXT, style="italic", va="center", clip_on=False)

    def dim(y0, y1, txt, xo, xt, rot=0, ha="left"):
        a.add_patch(FancyArrowPatch((xo, y0), (xo, y1), arrowstyle="<|-|>,head_length=2.2,head_width=1.1", color=SOFT,
                                    lw=0.5, shrinkA=0, shrinkB=0, clip_on=False))
        for yy in (y0, y1):
            a.plot([xo - 1.6, xo + 1.6], [yy, yy], color=SOFT, lw=0.5, clip_on=False)
        a.text(xt, (y0 + y1) / 2, txt, fontsize=FS, color=TEXT, va="center", ha=ha, rotation=rot, clip_on=False,
               linespacing=1.0)
    dim(57.5, 107.5, "gauge\n50 mm", 13.0, 16.0)
    dim(140, 165, "clamp\n25 mm", 13.0, 16.0)
    dim(0, 25, "clamp\n25 mm", 13.0, 16.0)
    dim(0, 165, "165 mm", -13.5, -18.0, rot=90, ha="center")
    return save(fig, "a_dogbone")


# ================================================================== a: video frames
FRAMES = [("20261009_160115_03", "crax_womega"), ("20261009_181604_10", "crax_womega"),
          ("20261009_160115_09", "crax_womega"), ("20261009_181604_11", "crax_womega"),
          ("20261009_181604_16", "crax_mwomega"), ("20261009_160115_07", "crax_wu"),
          ("20261009_191117_11", "regular_hexagon"), ("20261009_191117_01", "squashed_honeycomb"),
          ("20261009_191117_03", "squashed_honeycomb"),
          ("20261009_160115_12", "running_bond")]
H0 = 146                                            # common crop height (px), centred


def load_crops():
    out = {}
    for f in ("video_final_frame_crops.npz", "video_final_frame_crops_extra.npz"):
        src = np.load(st.DATA / "printed" / f, allow_pickle=True)
        for i in range(int(src["n"])):
            m = json.loads(str(src[f"meta{i}"]))
            out[m["key"]] = (src[f"crop{i}"], src[f"L{i}"], src[f"R{i}"], m)
    return out


def panel_a_frames():
    crops = load_crops()
    Wf = W - W_DOG
    ncol, gx, gy, hl = 5, 0.075, 0.07, 0.27         # hl: two label lines above each frame
    fw = (Wf - (ncol - 1) * gx) / ncol
    fh = fw * H0 / 424.0
    fig = plt.figure(figsize=(Wf, H_A))
    B = st.Box(fig)
    rec = []
    for i, (key, d) in enumerate(FRAMES):
        img0, L, R, m = crops[key]
        row = next(r for r in PR if r["key"] == key)
        img = img0.astype(float)
        dy = (img.shape[0] - H0) // 2
        img = img[dy:dy + H0] if dy >= 0 else np.pad(img, ((-dy, H0 - img.shape[0] + dy), (0, 0)))
        rr, cc = divmod(i, ncol)
        x = cc * (fw + gx)
        y = H_A - hl - rr * (fh + hl + gy) - fh
        ax = B.ax(x, y, fw, fh)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos", aspect="auto")
        frag = row["verdict"] == "fragmented"
        if not frag:                                                       # fragment outlines are not a crack
            for Fr in (L, R):
                if len(Fr):
                    ax.plot(Fr[:, 0], Fr[:, 1] - dy, color=CRACK, lw=0.6, alpha=0.95)
        else:
            ax.text(0.5, 0.5, "fragmented", transform=ax.transAxes, color="white", fontsize=FS, ha="center",
                    va="center")
        ax.set_xlim(0, img.shape[1] - 1)
        ax.set_ylim(img.shape[0] - 1, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:                                                         # 10 mm scale bar
            px = 10.0 * m["pxmm"]
            ax.plot([9, 9 + px], [img.shape[0] - 9] * 2, color="white", lw=1.2, solid_capstyle="butt")
            ax.text(9 + px / 2, img.shape[0] - 14, "10 mm", color="white", fontsize=FS, ha="center", va="bottom")
        ang = float(row["angle_deg"]) if row["angle_deg"] else None
        phi = int(float(row["phi_deg"]))
        B.text(x, y + fh + 0.145, st.label(d), color=tcol(d), va="bottom",
               fontweight=BOLD if d in ("crax_womega", "crax_wu", "crax_mwomega") else "normal")
        sub = f"{PHI} = {phi}°" + ("" if frag else f",  $\\theta$ = {ang:+.0f}°".replace("-", "−"))
        B.text(x, y + fh + 0.025, sub, color=TEXT, va="bottom")
        rec.append(dict(key=key, display=row["display"], design=d, phi=phi, verdict=row["verdict"], angle=ang))
    NUM["a_frames"] = rec
    return save(fig, "a_frames")


# ================================================================== b: stress -- gauge strain
# (design, raster angle L); L = 90 is phi = 0. CRAX-WΩ and CRAX-MWΩ were optimized over random directions, so phi = 0
# is one of their directions; CRAX-WU was optimized along phi = 0 (author 2026-10-22: show the trade-off)
UNI_B = [("crax_wu", 90), ("crax_womega", 90), ("running_bond", 0), ("squashed_honeycomb", 90)]
UNI_C = [("crax_wu", 90), ("crax_womega", 90), ("crax_mwomega", 90), ("running_bond", 0), ("squashed_honeycomb", 90),
         ("solid_vertical", 0)]
RANDOM_DIRECTIONS = ("crax_womega", "crax_mwomega")      # open mean markers in c


def panel_b():
    fig = plt.figure(figsize=(W_B, H_2))
    B = st.Box(fig)
    xa, ya = 0.47, 0.36
    a = B.ax(xa, ya, W_B - xa - 0.04, H_2 - ya - 0.08)
    rep_ids = {}
    for code, L in UNI_B:
        ts = group(code, L)
        rep = representative(ts)
        for t in ts:
            if not t["use_work"]:                                       # peak-only record: no valid strain axis
                continue
            u, F = trim(*curve(t["test"]))
            x, y = 100 * u / L_GRIP, F / A0 / (t["phi_solid"] * RHO)
            a.plot(x, y, color=st.color(code), lw=1.4 if t is rep else 0.65, alpha=1.0 if t is rep else 0.4,
                   zorder=4 if t is rep else 3)
        rep_ids[code] = rep["specimen_id"]
    a.set_xlim(0, 7.0)
    a.set_ylim(0, 34.0)
    a.set_xticks([0, 1, 2, 3, 4, 5, 6])
    a.set_yticks([0, 10, 20, 30])
    a.set_xlabel("gauge strain (%)", labelpad=1.5)
    a.set_ylabel("specific stress (kN m kg$^{-1}$)", labelpad=2)
    lab = {"running_bond": (31.2, f"{st.label('running_bond')}\n{PHI} = 90°"), "crax_wu": (26.9, st.label("crax_wu")),
           "squashed_honeycomb": (22.6, name2("squashed_honeycomb")),
           "crax_womega": (18.1, f"{st.label('crax_womega')}\n{PHI} = 0°")}
    for code, _L in UNI_B:
        ly, txt = lab[code]
        a.text(3.66, ly, txt, fontsize=FS, color=tcol(code), ha="left", va="center", linespacing=1.0,
               fontweight=BOLD if code in ("crax_wu", "crax_womega") else "normal")
    ins = a.inset_axes([0.11, 0.66, 0.24, 0.22])
    for t in group("solid_vertical", 0):
        u, F = trim(*curve(t["test"]))
        ins.plot(100 * u / L_GRIP, F / A0 / RHO, color=st.color("solid_vertical"), lw=0.85, zorder=3)
    rep = representative(group("crax_wu", 90))
    u, F = trim(*curve(rep["test"]))
    ins.plot(100 * u / L_GRIP, F / A0 / (rep["phi_solid"] * RHO), color=st.color("crax_wu"), lw=0.8, zorder=2)
    ins.set_xlim(0, 7.5)
    ins.set_ylim(0, 47)
    ins.set_xticks([0, 6])
    ins.set_yticks([0, 40])
    ins.tick_params(labelsize=FS_S, length=1.8, pad=1.2)
    ins.set_title("solid", fontsize=FS_S, color=TEXT, pad=1.5, loc="left")
    ins.patch.set_alpha(0.0)
    NUM["b"] = dict(representative_curve=rep_ids)
    return save(fig, "b_stress_strain")


# ================================================================== c: uniaxial dot rows
def panel_c():
    fig = plt.figure(figsize=(W_C, H_2))
    B = st.Box(fig)
    xa = 1.15
    wa = W_C - xa - 0.06
    top_leg, xlab, g = 0.33, 0.36, 0.06                  # top: legend row + the open-marker note
    ph = (H_2 - top_leg - 2 * xlab - g) / 2
    YL = (-0.62, len(UNI_C) - 0.38)
    yin = lambda yy: (yy - YL[0]) / (YL[1] - YL[0]) * ph
    specs = [("spec_sigma", "specific peak stress (kN m kg$^{-1}$)", [10, 15, 20, 30, 40], (9.6, 54)),
             ("spec_W", "specific work (J kg$^{-1}$)", [300, 1000, 3000], (118, 8500))]   # CRAX-WΩ phi = 0
    num = {}
    for k, (m, xl, ticks, xlim) in enumerate(specs):
        y0 = xlab + (1 - k) * (ph + xlab + g)
        ax = B.ax(xa, y0, wa, ph)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*YL)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels([f"{v:,}" if not (m == "spec_W" and v == 3000) else "" for v in ticks])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(xl, labelpad=1.5, ha="right", x=1.0)
        ax.axvline(cell_ci(m, "crax_wu", 90)[0], color=MUTE, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
        for i, (code, L) in enumerate(UNI_C):
            yy = len(UNI_C) - 1 - i
            if code == "solid_vertical":
                ax.axhspan(yy - 0.5, yy + 0.5, color=PAPER, lw=0, zorder=0)
            mu, ci, n = cell_ci(m, code, L)
            reps = sorted([t for t in group(code, L) if t[USE[m]]], key=lambda t: t[m])
            dq, ym = 0.15, 0.19
            for q, t in enumerate(reps):
                ax.scatter(t[m], yy - 0.13 - dq * q, s=7, color=st.color(code), edgecolor="none", alpha=0.85,
                           zorder=3)
            ax.plot(ci, [yy + ym] * 2, color=st.color(code), lw=1.1, zorder=4, solid_capstyle="butt")
            if code in RANDOM_DIRECTIONS:                 # optimized over random directions: open mean marker
                ax.scatter(mu, yy + ym, s=24, facecolor="white", edgecolor=st.color(code), lw=1.0, zorder=5)
            else:
                ax.scatter(mu, yy + ym, s=28, color=st.color(code), edgecolor="white", lw=0.6, zorder=5)
            B.text(xa - 0.06, y0 + yin(yy) + 0.01, st.label(code),
                   color=TEXT if code == "solid_vertical" else tcol(code), ha="right", va="center",
                   fontweight=BOLD if code in ("crax_wu", "crax_womega", "crax_mwomega") else "normal")
            num.setdefault(m, {})[code] = dict(mean=mu, ci95_raw=list(ci), n=n)
    fig.legend(handles=marker_handles([("mean", "mean, 95 % CI"), ("rep", "replicate")]), loc="upper left",
               bbox_to_anchor=(0.13 / W_C, 1.0), ncol=2, frameon=False, fontsize=FS, handlelength=1.1,
               handletextpad=0.25, columnspacing=0.6, borderpad=0.05, borderaxespad=0.0)
    B.marker(0.21, H_2 - 0.255, marker="o", ms=4.6, mfc="white", mec=SOFT, mew=1.0)
    B.text(0.30, H_2 - 0.255, "open: optimized over random directions", fontsize=FS_S, color=TEXT, va="center")
    NUM["c"] = num
    return save(fig, "c_uniaxial")


# ================================================================== d: printed crack angle vs load direction
def panel_d():
    fig = plt.figure(figsize=(W_D, H_2D))
    B = st.Box(fig)
    xl, yb, ht = 0.40, 0.36, H_2D - 0.36 - 0.37
    widths = {"crax_womega": 0.68, "regular_hexagon": 0.52, "squashed_honeycomb": 0.52, "crax_mwomega": 0.52}
    gx = 0.05
    ticks = {"crax_womega": [0, 30, 60, 90, 120, 150], "regular_hexagon": [0, 30, 45],
             "squashed_honeycomb": [0, 90, 120, 150], "crax_mwomega": [0, 30, 90, 150]}
    span = {"crax_womega": (-8, 173), "regular_hexagon": (-6, 51), "squashed_honeycomb": (-12, 172),
            "crax_mwomega": (-12, 172)}
    x = xl
    num = {}
    for j, d in enumerate(("crax_womega", "regular_hexagon", "squashed_honeycomb", "crax_mwomega")):
        ax = B.ax(x, yb, widths[d], ht)
        rec = []
        for r in [r for r in PR if r["design"] == d]:
            phi = float(r["phi_deg"])
            if d == "regular_hexagon":
                phi = phi % 60 if phi % 60 <= 45 else phi
            if r["verdict"] in RELIABLE:
                ax.scatter(phi, float(r["angle_deg"]), s=13, marker="o", color=tcol(d), edgecolor="white", lw=0.4,
                           zorder=4)
            elif r["verdict"] == "partial":
                ax.scatter(phi, float(r["angle_deg"]), s=13, marker="o", facecolor="white", edgecolor=tcol(d),
                           lw=0.7, zorder=4)
            elif r["verdict"] == "fragmented":
                ax.text(phi, -58, "F", fontsize=FS, color=TEXT, ha="center", va="bottom")
            elif r["verdict"] == "outside_view":                       # break inside a grip
                ax.text(phi, -58, "J", fontsize=FS, color=TEXT, ha="center", va="bottom")
            if d in ("squashed_honeycomb", "regular_hexagon") and r["lattice_dirs_deg"]:
                for a_ in [float(v) for v in r["lattice_dirs_deg"].split()]:   # measured cell-row directions
                    a_ = (a_ + 90) % 180 - 90
                    if abs(a_) <= 54:
                        ax.plot([phi - span[d][1] * 0.025, phi + span[d][1] * 0.025], [a_, a_], color=MUTE, lw=0.6,
                                alpha=0.7, zorder=2)
            rec.append(dict(key=r["key"], phi_plot=phi, verdict=r["verdict"],
                            angle=float(r["angle_deg"]) if r["angle_deg"] else None))
        ax.axhline(0, color=RULE, lw=0.6, zorder=1)
        ax.set_xlim(*span[d])
        ax.set_ylim(-60, 60)
        ax.set_xticks(ticks[d])
        if d == "crax_womega":
            ax.set_xticklabels(["0", "", "60", "", "120", ""])
        elif d in ("squashed_honeycomb", "crax_mwomega"):
            ax.set_xticklabels(["0", "90", "", "150"] if d == "squashed_honeycomb" else ["0", "", "90", "150"])
        ax.set_yticks([-60, -30, 0, 30, 60] if j == 0 else [])
        if j > 0:
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("crack angle $\\theta$ (°)", labelpad=1.5)
        ax.set_title(name2(d), fontsize=FS, color=tcol(d), pad=2.5, loc="left",
                     fontweight=BOLD if d in ("crax_womega", "crax_mwomega") else "normal")
        if d == "crax_womega":
            hv = PS["designs"]["crax_womega"]["angle_vs_phi_harmonic"]
            ax.text(0.99, 0.99, f"no dependence\non {PHI} (p = {hv['p']:.2f})", transform=ax.transAxes,
                    fontsize=FS_S, color=TEXT, ha="right", va="top", linespacing=1.0)
            num["crax_womega_harmonic"] = hv
        num[d] = rec
        x += widths[d] + gx
    B.text(xl + (x - gx - xl) / 2, 0.025, f"load direction {PHI} (°)", fontsize=FS, color=TEXT, ha="center",
           va="bottom")
    NUM["d"] = num
    return save(fig, "d_crack_angle")


# ================================================================== e: direction profiles (peak, work)
ROSE = ["crax_womega", "squashed_honeycomb", "regular_hexagon"]
E_DES = ["crax_womega", "crax_mwomega", "squashed_honeycomb", "regular_hexagon"]
ROWS = [dict(m="spec_sigma", unit="kN m kg$^{-1}$", ticks=[0.6, 0.8, 1.0, 1.2, 1.4, 1.6]),
        dict(m="spec_W", unit="J kg$^{-1}$", ticks=[0.5, 1.0, 1.5, 2.0])]


def panel_e():
    fig = plt.figure(figsize=(W_E, H_3))
    B = st.Box(fig)
    xl, gp, gg = 0.52, 0.05, 0.14
    nd = len(E_DES)
    wp = (W_E - 2 * xl - 2 * (nd - 1) * gp - gg - 0.02) / (2 * nd)
    leg_h, xlab, top = 0.20, 0.33, 0.48
    rh = H_3 - leg_h - xlab - top
    GX = [0.0, xl + nd * wp + (nd - 1) * gp + gg]
    y0 = leg_h + xlab
    REP_DX, REP_SP = 7.5, 1.3
    num = {}
    ylab = {"spec_sigma": "specific peak stress\n÷ rose mean", "spec_W": "specific work\n÷ rose mean"}
    for k, R in enumerate(ROWS):
        m = R["m"]
        lo, hi = [], []
        for d in E_DES:
            pr, rm = profile(m, d), design_stats(m, d)["mean"]
            vv = [t[m] / rm for t in group(d, None)]
            lo += [c[0] / rm for c in pr["ci95_pooled_t"]] + vv
            hi += [c[1] / rm for c in pr["ci95_pooled_t"]] + vv
        spn = max(hi) - min(lo)
        ylim = (min(lo) - 0.05 * spn, max(hi) + 0.15 * spn)
        for j, d in enumerate(E_DES):
            xa = GX[k] + xl + j * (wp + gp)
            ax = B.ax(xa, y0, wp, rh)
            pr, rm = profile(m, d), design_stats(m, d)["mean"]
            means = dict(zip(pr["raster_angles"], pr["means"]))
            cis = dict(zip(pr["raster_angles"], pr["ci95_pooled_t"]))
            ns = dict(zip(pr["raster_angles"], pr["n_per_direction"]))
            ax.axhline(1.0, color=MUTE, lw=0.6, zorder=1)
            pts = sorted((ph, L, act) for L in pr["raster_angles"] for ph, act in expanded(d, L))
            xs = [p[0] for p in pts] + [180]
            ys = [means[p[1]] / rm for p in pts] + [means[pts[0][1]] / rm]
            ax.plot(xs, ys, color=st.color(d), lw=1.0 if d != "crax_mwomega" else 0.8, zorder=2,
                    ls="-" if d != "crax_mwomega" else (0, (3, 2)))      # CRAX-MWΩ: dashed across unprinted directions
            ytxt = ylim[1] - 0.06 * (ylim[1] - ylim[0])
            low = sorted(ph for ph, L, act in pts if ns[L] < 3)
            nx, i_ = {}, 0
            while i_ < len(low):
                if i_ + 1 < len(low) and low[i_ + 1] - low[i_] < 25:
                    mid_ = (low[i_] + low[i_ + 1]) / 2
                    nx[low[i_]], nx[low[i_ + 1]] = mid_ - 17, mid_ + 17
                    i_ += 2
                else:
                    nx[low[i_]] = low[i_]
                    i_ += 1
            for ph, L, act in sorted(pts):
                c0, c1 = cis[L][0] / rm, cis[L][1] / rm
                ax.plot([ph, ph], [c0, c1], color=st.color(d), lw=0.9, alpha=1.0 if act else 0.4, zorder=3,
                        solid_capstyle="butt")
                if act:
                    ax.scatter(ph, means[L] / rm, s=15, color=st.color(d), edgecolor="white", lw=0.5, zorder=5)
                else:
                    ax.scatter(ph, means[L] / rm, s=12, facecolor="white", edgecolor=st.color(d), lw=0.8, zorder=5)
                if ns[L] < 3:
                    ax.text(max(nx[ph], 12), ytxt, f"n={ns[L]}", fontsize=FS_S, color=TEXT, ha="center",
                            va="center", zorder=6)
            for L in pr["raster_angles"]:
                ph0 = phi_of(d, L)
                reps = sorted(group(d, L), key=lambda t: t[m])
                for q, t in enumerate(reps):
                    x = ph0 + REP_DX + (q - (len(reps) - 1) / 2) * REP_SP
                    v = t[m] / rm
                    assert t[USE[m]], ("excluded specimen in panel e", d, L, m)
                    if t["two_load"]:                         # reload after an early grip slip: triangle
                        ax.scatter(x, v, s=13, marker="^", color=st.color(d), edgecolor="white", lw=0.3, zorder=6)
                    else:
                        ax.scatter(x, v, s=5, color=st.color(d), edgecolor="none", alpha=0.7, zorder=4)
            ax.set_xlim(-19, 193)
            ax.set_ylim(*ylim)
            ax.xaxis.set_major_locator(FixedLocator([0, 30, 60, 90, 120, 150, 180]))
            ax.set_xticklabels(["0", "", "60", "", "120", "", ""])
            ax.yaxis.set_major_locator(FixedLocator(R["ticks"]))
            if j == 0:
                ax.set_ylabel(ylab[m], labelpad=2, linespacing=1.05)
            else:
                ax.set_yticklabels([])
            if j == 1:
                ax.set_xlabel(f"load direction {PHI} (°)", labelpad=1.5, x=1.0 + gp / wp / 2, ha="center")
            B.text(xa, y0 + rh + 0.03, f"max/min {pr['swing_max_over_min']:.2f}", color=TEXT, va="bottom")
            B.text(xa, y0 + rh + 0.185, name2(d), fontsize=FS, color=tcol(d), va="bottom",
                   fontweight=BOLD if d in ("crax_womega", "crax_mwomega") else "normal")
            num.setdefault(m, {})[d] = dict(rose_mean=rm, raster_angles=pr["raster_angles"],
                                                  n=pr["n_per_direction"], means=pr["means"],
                                                  max_over_min=pr["swing_max_over_min"])
    hs = [Line2D([], [], ls="-", lw=1.0, color=TEXT, marker="o", ms=5.2, mfc=TEXT, mec="white", mew=0.6,
                 label="tested-direction mean (95 % CI)"),
          Line2D([], [], ls="", marker="o", ms=4.4, mfc="white", mec=TEXT, mew=0.8,
                 label="replotted at a symmetry-equivalent direction"),
          Line2D([], [], ls="", marker="o", ms=2.8, mfc=TEXT, mec="none", label="replicate"),
          Line2D([], [], ls="", marker="^", ms=3.8, mfc=TEXT, mec="white", mew=0.3,
                 label="reloaded after an early grip slip")]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.02 / W_E, 0.0), ncol=4, frameon=False, fontsize=FS,
               handlelength=1.5, handletextpad=0.35, columnspacing=1.1, borderpad=0.0, borderaxespad=0.0)
    NUM["e"] = num
    return save(fig, "e_profiles")


# ================================================================== f: rose summary
def panel_f(W_F):
    fig = plt.figure(figsize=(W_F, H_4))
    B = st.Box(fig)
    xs0 = 1.14
    ws = min(1.10, W_F - xs0 - 0.06 - 1.14)
    xt = xs0 + ws + 0.06
    leg_top, xlab, g1 = 0.20, 0.34, 0.12
    sh = (H_4 - leg_top - 2 * xlab - g1) / 2
    SY = [H_4 - leg_top - sh, H_4 - leg_top - sh - xlab - g1 - sh]
    SYL = (-1.80, 2.40)                               # rows: CRAX-WΩ 2, honeycomb 1, hexagon 0, CRAX-MWΩ -1
    num = {}
    for k, R in enumerate(ROWS):
        m = R["m"]
        sy0 = SY[k]
        sx = B.ax(xs0, sy0, ws, sh)
        sx.set_ylim(*SYL)
        sx.set_yticks([])
        sx.spines["left"].set_visible(False)
        vals, cap = [], 0.065

        def ci_line(ci, yy, col):
            sx.plot(ci, [yy] * 2, color=col, lw=1.0, zorder=4, solid_capstyle="butt")
            for xv in ci:
                sx.plot([xv, xv], [yy - cap, yy + cap], color=col, lw=0.8, zorder=4)
        for i, d in enumerate(ROSE + ["crax_mwomega"]):
            yy = 2 - i
            D, pr = design_stats(m, d), profile(m, d)
            wl = D["weakest_raster_angle"]
            iw = pr["raster_angles"].index(wl)
            wm, wci, wn = pr["means"][iw], pr["ci95_pooled_t"][iw], pr["n_per_direction"][iw]
            ym, yw = yy + 0.22, yy - 0.12
            sx.plot([wm, D["mean"]], [yw, ym], color=RULE, lw=0.8, zorder=1)
            sx.scatter(D["mean"], ym, s=15, color=st.color(d), edgecolor="white", lw=0.5, zorder=3)
            ci_line(D["ci95"], ym, st.color(d))
            sx.scatter(wm, yw, s=15, marker="D", facecolor="white", edgecolor=st.color(d), lw=0.9, zorder=3)
            ci_line(wci, yw, st.color(d))
            wphi = phi_of(d, wl)
            sx.annotate(phi_txt(d, wphi) + (f", n={wn}" if wn < 3 else ""), (wm, yw), (0, -4.0),
                        textcoords="offset points", fontsize=FS_S, color=TEXT, ha="center", va="top")
            vals += [D["ci95"][0], D["ci95"][1], wci[0], wci[1]]
            ylab_ = sy0 + (yy - SYL[0]) / (SYL[1] - SYL[0]) * sh
            if d == "crax_mwomega":                                # four printed directions, no full rose, no ratio
                B.text(xs0 - 0.06, ylab_ + 0.06, "CRAX-MWΩ", color=tcol(d), ha="right", va="center", fontweight=BOLD)
                B.text(xs0 - 0.06, ylab_ - 0.07, "4 directions", fontsize=FS_S, color=TEXT, ha="right", va="center")
            else:
                B.text(xs0 - 0.06, ylab_, st.label(d), color=tcol(d), ha="right", va="center",
                       fontweight=BOLD if d == "crax_womega" else "normal")
            num.setdefault(m, {}).setdefault("summary", {})[d] = dict(
                rose_mean=D["mean"], rose_ci95_raw=D["ci95"], weakest_raster_angle=wl, weakest_phi=wphi,
                weakest_mean=wm, weakest_ci95_pooled_t=wci, weakest_n=wn)
        spn = max(vals) - min(vals)
        lo_, hi_ = min(vals) - 0.16 * spn, max(vals) + 0.06 * spn
        sx.set_xlim(lo_, hi_)
        tk = {"spec_sigma": [8, 10, 12, 14, 16], "spec_W": [100, 200]}[m]
        sx.xaxis.set_major_locator(FixedLocator([v for v in tk if lo_ <= v <= hi_]))
        sx.set_xlabel(("specific peak stress (" if k == 0 else "specific work (") + R["unit"] + ")", labelpad=1.5,
                      ha="right", x=1.0)
        if k == 0:
            sx.legend(handles=marker_handles([("mean", "rose mean"), ("worst", "weakest direction")]),
                      loc="lower left", bbox_to_anchor=((0.22 - xs0) / ws, 1.0), ncol=2, frameon=False, fontsize=FS,
                      handlelength=1.5, handletextpad=0.35, columnspacing=1.0, borderpad=0.1, borderaxespad=0.15)
        yrow = lambda r: sy0 + (r - SYL[0]) / (SYL[1] - SYL[0]) * sh
        B.text(xt, yrow(2) + 0.03, "CRAX-WΩ ÷ design below", fontsize=FS_S, color=TEXT, va="center")
        for i, d in enumerate(("squashed_honeycomb", "regular_hexagon")):
            r = P["crax_womega_rose_over"][m][d]
            yt = yrow(1 - i)
            B.text(xt, yt + 0.055,
                   f"mean ×{r['raw']['ratio']:.2f} [{r['raw']['ci95'][0]:.2f}, {r['raw']['ci95'][1]:.2f}]",
                   fontsize=FS_S, color=TEXT, va="center")
            B.text(xt, yt - 0.055, f"weakest ×{r['weakest_direction_ratio']:.2f} "
                   f"(null {r['weakest_ratio_expected_under_equal_isotropy']:.2f})", fontsize=FS_S, color=TEXT,
                   va="center")
            num[m].setdefault("crax_womega_over", {})[d] = dict(
                rose_raw=r["raw"], weakest_ratio=r["weakest_direction_ratio"],
                weakest_null=r["weakest_ratio_expected_under_equal_isotropy"])
        hh = P["regular_hexagon_rose_over_squashed_honeycomb"][m]
        yh = yrow(0) - 0.30
        B.text(xt, yh + 0.11, "regular hexagon ÷", fontsize=FS_S, color=TEXT, va="center")
        B.text(xt, yh, "squashed honeycomb", fontsize=FS_S, color=TEXT, va="center")
        B.text(xt, yh - 0.11,
               f"mean ×{hh['raw']['ratio']:.2f} [{hh['raw']['ci95'][0]:.2f}, {hh['raw']['ci95'][1]:.2f}]",
               fontsize=FS_S, color=TEXT, va="center")
        B.text(xt, yh - 0.22, f"weakest ×{hh['weakest_direction_ratio']:.2f} "
               f"(null {hh['weakest_ratio_expected_under_equal_isotropy']:.2f})", fontsize=FS_S, color=TEXT,
               va="center")
        num[m]["regular_hexagon_over_squashed_honeycomb"] = dict(
            rose_raw=hh["raw"], weakest_ratio=hh["weakest_direction_ratio"],
            weakest_null=hh["weakest_ratio_expected_under_equal_isotropy"])
    NUM["f"] = num
    return save(fig, "f_rose_summary")


# ================================================================== g: 3D printed direction dependence
def panel_g():
    """printed D (elastic modulus, peak stress, work) of the three printed roses, simulated positions as references;
    drawn in the style of Fig. 3b"""
    st.apply()
    w, h = G3D_SIZE
    fig = plt.figure(figsize=(w, h))
    B = st.Box(fig)
    _, rec = F3.draw_3d(fig, [0.16 / w, 0.165, (w - 0.20) / w, 0.77], "printed", zoom=0.80,
                        lims=F3.LIM3_PRINTED, ticks=F3.TICK3_PRINTED, cube=0.012,
                        iso_off=(-7, 15), iso_txt="isotropic\nin all three\n($D$ = 0)", iso_va="center")
    yl0 = h - 0.12
    B.marker(0.10, yl0, marker="o", ms=5.0, mfc="white", mec=TEXT, mew=1.1)
    B.text(0.19, yl0, f"open: printed, {F3.PRINT_REGIME}", fontsize=FS, color=TEXT, va="center")
    B.marker(0.10, yl0 - 0.16, marker="o", ms=3.4, mfc=TEXT, mec="none", alpha=0.45)
    B.text(0.19, yl0 - 0.16, f"small: simulated, {F3.SIM_REGIME}", fontsize=FS, color=TEXT, va="center")
    B.vline(0.10, yl0 - 0.38, yl0 - 0.26, color=TEXT, lw=1.2)
    for yc in (yl0 - 0.38, yl0 - 0.26):
        B.hline(0.075, 0.125, yc, color=TEXT, lw=1.0)
    B.text(0.19, yl0 - 0.32, "bars: 95 % CI (printed)", fontsize=FS, color=TEXT, va="center")
    NUM["g"] = rec
    p = st.save_panel(fig, NAME, "g_3d")
    st.apply(RC)
    return p


def main():
    gw, gh = G3D_SIZE
    W_F = W - gw - 0.08
    pg = panel_g()
    st.apply(RC)
    pa_dog = panel_a_dogbone()
    pa_fr = panel_a_frames()
    pb, pc, pd_ = panel_b(), panel_c(), panel_d()
    pe, pf = panel_e(), panel_f(W_F)
    y2 = H_A + GAP
    y3 = y2 + H_2 + GAP
    y4 = y3 + H_3 + GAP
    H = y4 + max(H_4, gh)
    items = [(pa_dog, 0.0, 0.0), (pa_fr, W_DOG, 0.0),
             (pb, 0.0, y2), (pc, W_B + 0.06, y2), (pd_, W_B + W_C + 0.12, y2),
             (pe, 0.0, y3), (pf, 0.0, y4), (pg, W - gw, y4)]
    letters = [("a", 0.0, 0.0), ("b", 0.0, y2), ("c", W_B + 0.06, y2), ("d", W_B + W_C + 0.12, y2),
               ("e", 0.0, y3), ("f", 0.0, y4), ("g", W - gw - 0.20, y4)]
    st.compose(NAME, items, (W, H), letters)
    st.write_numbers(NAME, NUM)


if __name__ == "__main__":
    main()
