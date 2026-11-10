#!/usr/bin/env python3
"""Fig. 2, standard problems and uniaxial certification: (a) SIMP compliance twin and CRAX peak-load / work twins of
four standard problems with their final damage, (b) CRAX twin / SIMP twin ratios of work and peak load on eight
problems, (c) the gallery of certified cells, (d) the paired uniaxial certification of CRAX-WU (and CRAX-WU-LV)
against each reference, (e) specific peak stress against specific work under uniaxial strain.

Data:
  a, b  data/standard_problems/twin_rows.csv (work and peak load of every twin: deterministic field + 4 realizations)
        and data/standard_problems/fields/ (design, final damage and boundary conditions of the deterministic run)
  c     designs/<key>/ (CRAX-MWΩ: the 0.5 level set of its physical density; SIMP-KU-LV: the evaluated structure)
  d, e  data/certification/certification_rows.csv (48 realizations per design) and
        data/certification/statistics_anchor_crax_wu{,_lv}.json (work statistics, read, not recomputed); the
        peak-stress intervals and the design-mean intervals are computed here with the certification estimators.
        The references include running bond at phi = 90 deg (bricks along the load; design running_bond_phi90 in
        the rows, running bond's divisor): a row of d below running bond at phi = 0 deg, and the running-bond point
        of e. Its statistics are drawn after all the others (own generator, seed 20261011), so the other intervals
        keep their draws; Holm over the eight references in every column of d.

Twin selection (one CRAX twin per problem, the same one in a and b): the fracture-optimized twin with the highest
4-field geometric-mean work ratio. The stiffness reference of each twin is the SIMP twin of its own evaluation run
when that run has one, else of the first run of the problem that has one (same realizations).

Output: out/fig2_certification.pdf / .png; every number drawn in out/fig2_certification_numbers.json.
"""
import math
from collections import defaultdict

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

import datasets as ds
import style as st

NAME = "fig2_certification"
RC = {"xtick.major.pad": 2.0, "ytick.major.pad": 2.0}
TXT, MUTE, RULE, PAPER, SOFT = st.TEXT, st.MUTE, st.RULE, st.PAPER, st.SOFT
GREY_D, GREY_M = st.GREY_D, st.GREY_M
DESIGN, DAMAGE = st.DESIGN, st.DAMAGE
INK = st.TEXT
# twins (benchmark structures, not designs of the palette) are neutral
TW_SIMP = LinearSegmentedColormap.from_list("tw_simp", ["#ffffff", GREY_M])
TW_CRAX = LinearSegmentedColormap.from_list("tw_crax", ["#ffffff", GREY_D])
MK_DESIGN, MS_DESIGN = st.DEFAULT_MARKER, 5.0
B8, B7, TT = st.BODY, st.SMALL, st.TITLE
BOLD = "bold"
GAP = 0.11                                      # horizontal gap between panels in a row (in)
IND = st.LETTER_W
WBR = 2.45                                      # twin-ratio width
WA = st.FULL_W - WBR - GAP                      # twins width
HC = 1.14                                       # gallery height
HR3 = 3.15                                      # row 3 height (d | e)
WD = 3.97                                       # forest width
WE = st.FULL_W - WD - GAP                       # scatter width
TIEGREY = st.TIE
NUM = {"a": {}, "b": {}, "c": {}, "d": {}, "e": {}}

# ------------------------------------------------------------------ standard problems: twin ratios
PROBLEMS = [  # label, evaluation runs pooled (order matters for the stiffness reference), problem key
    ("V-notch TPB", ["vnotch_bending"], "vnotch_bending"),
    ("slot-notch TPB", ["bending_warm", "bending_uniform"], "slot_notch_bending"),
    ("unnotched TPB", ["bending_warm", "bending_uniform"], "unnotched_bending"),
    ("SENT shear", ["sent_shear"], "sent_shear"),
    ("cantilever", ["cantilever_work_warm", "cantilever_work_uniform", "cantilever_peak"], "cantilever_bottom_corner"),
    ("pre-cracked cantilever", ["precracked_cantilever_work", "precracked_cantilever_peak"], "precracked_cantilever"),
    ("L-bracket (Winkler)", ["l_bracket_work", "l_bracket_peak"], "l_bracket"),
    ("mixed-mode SENT", ["sent_mixed_mode_warm", "sent_mixed_mode_uniform"], "sent_mixed_mode"),
]
TIE = "mixed-mode SENT"
SAMPLES = ("0", "1", "2", "3")
ALL_TWINS = defaultdict(list)


def recipe(variant, obj):
    o = {"work": "work-optimized", "peak_load": "peak-optimized"}[obj]
    return f"{o}, {variant.split('_')[0]} start"


def twin_ratios():
    table = ds.read_csv(st.DATA / "standard_problems" / "twin_rows.csv")
    out = []
    for lab, runs, prob in PROBLEMS:
        rows = [r for r in table if r["problem"] == prob and r["evaluation_run"] in runs]
        ref_by_run = defaultdict(dict)
        for r in rows:
            if r["objective"] == "stiffness":
                ref_by_run[r["evaluation_run"]][r["sample"]] = r
        ref_pool = ref_by_run[[d for d in runs if d in ref_by_run][0]]
        cands = defaultdict(dict)
        for r in rows:
            if r["objective"] != "stiffness":
                cands[(r["variant"], r["objective"], r["evaluation_run"])][r["sample"]] = r
        best = None
        for (var, obj, run), mine in cands.items():
            ref = ref_by_run.get(run) or ref_pool
            q = {}
            for k in ("work", "peak_load"):
                f = np.array([float(mine[s][k]) / float(ref[s][k]) for s in SAMPLES])
                q[k] = dict(fields=f, gm=math.exp(np.log(f).mean()), wins=int((f > 1).sum()),
                            det=float(mine["det"][k]) / float(ref["det"][k]))
            rec = dict(label=lab, problem=prob, variant=var, objective=obj, run=run, recipe=recipe(var, obj),
                       ref_run=ref["det"]["evaluation_run"], **q)
            if best is None or rec["work"]["gm"] > best["work"]["gm"]:
                best = rec
            ALL_TWINS[lab].append(rec)
        out.append(best)
    return out


def best_per_objective(lab):
    """(a): for each objective, the start (warm / uniform) whose twin has the higher geo-mean work ratio"""
    out = {}
    for obj in ("peak_load", "work"):
        c = [r for r in ALL_TWINS[lab] if r["objective"] == obj]
        out[obj] = max(c, key=lambda r: r["work"]["gm"]) if c else None
    return out


def field_file(run, prob, variant):
    return np.load(st.DATA / "standard_problems" / "fields" / f"{run}__{prob}__{variant}.npz")


def elem_damage(z):
    """element damage (mean of 4 nodes) on solid elements (rho > 0.5), 0 elsewhere; aligned with the rho image"""
    rho = np.asarray(z["rho"], float)
    nelx, nely = int(z["nelx"]), int(z["nely"])
    coords, conn = np.asarray(z["coords"]), np.asarray(z["conn"])
    hx, hy = float(z["width"]) / nelx, float(z["height"]) / nely
    cen = coords[conn].mean(axis=1)
    ix = np.clip(np.floor(cen[:, 0] / hx).astype(int), 0, nelx - 1)
    iy = np.clip(np.floor(cen[:, 1] / hy).astype(int), 0, nely - 1)
    de = np.asarray(z["d_final"])[conn].mean(axis=1)
    E = np.zeros((nely, nelx))
    solid = rho[iy, ix] > 0.5
    E[iy[solid], ix[solid]] = de[solid]
    return rho, np.clip(E, 0, 1)


# ------------------------------------------------------------------ boundary-condition glyphs
def glyph_support(ax, x, y, s, roller=False):
    tri = Polygon([[x, y], [x - 0.55 * s, y - s], [x + 0.55 * s, y - s]], closed=True, fc="white", ec=SOFT, lw=0.7,
                  zorder=6, clip_on=False)
    ax.add_patch(tri)
    gy = y - s - (0.35 * s if roller else 0.0)
    ax.plot([x - 0.8 * s, x + 0.8 * s], [gy, gy], color=SOFT, lw=0.8, zorder=6, clip_on=False)


def glyph_clamp(ax, p0, p1, side, s):
    (x0, y0), (x1, y1) = p0, p1
    ax.plot([x0, x1], [y0, y1], color=SOFT, lw=1.0, zorder=6, solid_capstyle="butt", clip_on=False)
    n = max(3, int(round(np.hypot(x1 - x0, y1 - y0) / (0.9 * s))))
    for t in np.linspace(0, 1, n + 1)[:-1] + 0.5 / n:
        x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        if side == "below":
            ax.plot([x + 0.35 * s, x - 0.35 * s], [y, y - 0.7 * s], color=SOFT, lw=0.6, zorder=6, clip_on=False)
        else:
            ax.plot([x, x - 0.7 * s], [y + 0.35 * s, y - 0.35 * s], color=SOFT, lw=0.6, zorder=6, clip_on=False)


def glyph_arrow(ax, tail, head):
    ax.add_patch(FancyArrowPatch(tail, head, arrowstyle="-|>", mutation_scale=6.5, color=INK, lw=0.9, zorder=7,
                                 shrinkA=0, shrinkB=0, clip_on=False))


def node_xy(z, dofs):
    return np.asarray(z["coords"])[np.asarray(dofs, int) // 2]


def draw_bcs(ax, key, z):
    fu, ld = np.asarray(z["fixed_u"], int), np.asarray(z["load_dofs"], int)
    lxy, fxy = node_xy(z, ld), node_xy(z, np.setdiff1d(fu, ld))
    df = np.asarray(z["d_fixed"], int)
    if key == "tpb":
        s = 0.045
        glyph_support(ax, fxy[:, 0][fxy[:, 0] < 0.5].mean(), 0.0, s)
        glyph_support(ax, fxy[:, 0][fxy[:, 0] > 0.5].mean(), 0.0, s, roller=True)
        xc = lxy[:, 0].mean()
        glyph_arrow(ax, (xc, 0.5 + 0.10), (xc, 0.5 + 0.005))
    elif key == "cant":
        s = 0.04
        for sel in (fxy[:, 1] < 0.25, fxy[:, 1] > 0.25):
            ys = fxy[sel & (fxy[:, 0] < 0.5), 1]
            glyph_clamp(ax, (0.0, ys.min()), (0.0, ys.max()), "left", s)
        x0, y0 = lxy[:, 0].mean(), lxy[:, 1].min()
        glyph_arrow(ax, (x0 + 0.025, y0 - 0.005), (x0 + 0.025, y0 - 0.11))
    elif key == "shear":
        s = 0.05
        bot = fxy[fxy[:, 1] < 0.5]
        glyph_clamp(ax, (bot[:, 0].min(), 0.0), (bot[:, 0].max(), 0.0), "below", s)
        glyph_arrow(ax, (0.30, 1.0 + 0.05), (0.70, 1.0 + 0.05))
    elif key == "lbr":
        s = 0.05
        bot = fxy[fxy[:, 1] < 0.25]
        glyph_clamp(ax, (bot[:, 0].min(), 0.0), (bot[:, 0].max(), 0.0), "below", s)
        xc, yc = lxy[:, 0].mean(), lxy[:, 1].mean()
        glyph_arrow(ax, (xc, yc - 0.16), (xc, yc - 0.005))
    if df.size:                                                    # seeded crack / notch
        cxy = np.asarray(z["coords"])[df]
        if np.ptp(cxy[:, 0]) > np.ptp(cxy[:, 1]):
            ax.plot([cxy[:, 0].min(), cxy[:, 0].max()], [cxy[:, 1].mean()] * 2, color=INK, lw=0.9, zorder=5,
                    solid_capstyle="butt")
        else:
            ax.plot([cxy[:, 0].mean()] * 2, [cxy[:, 1].min(), cxy[:, 1].max()], color=INK, lw=0.9, zorder=5,
                    solid_capstyle="butt")


def outline(ax, key, color=RULE):
    if key == "lbr":
        xs, ys = [0, 0.5, 0.5, 1, 1, 0, 0], [0, 0, 0.5, 0.5, 1, 1, 0]
    else:
        h = 1.0 if key in ("shear", "mixed") else 0.5
        xs, ys = [0, 1, 1, 0, 0], [0, 0, h, h, 0]
    ax.plot(xs, ys, color=color, lw=0.7, zorder=4, solid_joinstyle="miter")


# ------------------------------------------------------------------ (a) twins with final damage
B_PROBLEMS = [  # label in (b), glyph key, padded view (x0, x1, y0, y1)
    ("V-notch TPB", "tpb", (-0.04, 1.04, -0.075, 0.615)),
    ("cantilever", "cant", (-0.05, 1.06, -0.13, 0.515)),
    ("SENT shear", "shear", (-0.03, 1.03, -0.075, 1.095)),
    ("L-bracket (Winkler)", "lbr", (-0.03, 1.03, -0.075, 1.02)),
]
B_ROWS = [(None, "stiff"), ("peak_load", "crax"), ("work", "crax")]   # objective (None = SIMP twin), colour map
A_TITLES = {"V-notch TPB": "V-notch TPB", "cantilever": "cantilever,\nbottom-corner load", "SENT shear": "SENT shear",
            "L-bracket (Winkler)": "L-bracket\n(Winkler)"}
A_ROWS = {None: ("SIMP\ncompliance", GREY_M), "peak_load": ("CRAX\npeak load", GREY_D), "work": ("CRAX\nwork", GREY_D)}


def panel_a(R):
    sel = {r["label"]: r for r in R}
    views = [v for *_, v in B_PROBLEMS]
    asp = [(v[1] - v[0]) / (v[3] - v[2]) for v in views]
    LW, TB, G1, RG = 0.80, 0.30, 0.07, 0.37             # label column, title band, gap under SIMP, text band (in)
    CGS, RM = (0.09, 0.09, 0.11), 0.06                  # column gaps, right margin
    H = (WA - LW - sum(CGS) - RM) / sum(asp)            # design row height (in)
    FW, FH = WA, TB + 3 * H + G1 + 2 * RG
    fig = st.new_fig(FW, FH)
    st.letter(fig, "a")
    yb = [FH - TB - H, FH - TB - 2 * H - G1, FH - TB - 3 * H - G1 - RG]      # bottom of each row, top row first
    x = LW
    for ci, ((lab, key, v), a_) in enumerate(zip(B_PROBLEMS, asp)):
        w = H * a_
        r = sel[lab]
        per = best_per_objective(lab)
        NUM["a"][lab] = {}
        for i, (obj, cm) in enumerate(B_ROWS):
            if obj is None:
                z = field_file(r["ref_run"], r["problem"], "stiffness_twin")
            else:
                t = per[obj]
                z = field_file(t["run"], t["problem"], t["variant"])
            a = st.ax_in(fig, x, yb[i], w, H)
            rho, E = elem_damage(z)
            ext = [0, float(z["width"]), 0, float(z["height"])]
            fr_ = max((ext[1] - ext[0]) / (v[1] - v[0]), (ext[3] - ext[2]) / (v[3] - v[2]))   # zoomed window
            a.imshow(**st.hi(a, rho, extent=ext, frac=fr_), cmap=TW_SIMP if cm == "stiff" else TW_CRAX,
                     origin="lower", vmin=0, vmax=1, zorder=1)
            a.imshow(**st.hi(a, E, extent=ext, frac=fr_), cmap=DAMAGE, origin="lower", vmin=0, vmax=1, zorder=2)
            outline(a, key)
            draw_bcs(a, key, z)
            a.set_xlim(v[0], v[1])
            a.set_ylim(v[2], v[3])
            a.set_aspect("equal")
            a.axis("off")
            if obj is not None:
                NUM["a"][lab][obj] = {"recipe": t["recipe"], "W_gm": round(t["work"]["gm"], 2),
                                      "P_gm": round(t["peak_load"]["gm"], 2)}
        st.text_in(fig, x, FH - 0.005, A_TITLES[lab], fontsize=TT, va="top", linespacing=1.05)
        x += w + (CGS[ci] if ci < 3 else 0)
    for i, (obj, _cm) in enumerate(B_ROWS):
        yc = yb[i] + H / 2
        txt, sw = A_ROWS[obj]
        fig.patches.append(Rectangle((0.0, (yc - 0.045) / FH), 0.09 / FW, 0.09 / FH, transform=fig.transFigure,
                                     fc=sw, ec="none"))
        st.text_in(fig, 0.13, yc, txt, fontsize=B8, va="center", fontweight=BOLD, linespacing=1.1)
    st.text_in(fig, 0.03, 0.29, "damage", fontsize=B8, va="bottom")
    ca = st.ax_in(fig, 0.03, 0.20, 0.52, 0.07)
    g = np.linspace(0, 1, 256)[None, :]
    ca.imshow(np.repeat(g, 2, 0), cmap=DAMAGE, aspect="auto", extent=[0, 1, 0, 1])
    ca.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=RULE, lw=0.6))
    ca.set_yticks([])
    ca.set_xticks([0, 1])
    ca.tick_params(labelsize=B8, length=1.5, pad=1)
    for sp in ca.spines.values():
        sp.set_visible(False)
    st.check_bounds(fig, "a")
    return st.save_panel(fig, NAME, "a"), FH


# ------------------------------------------------------------------ (b) twin-ratio dot plot
def panel_b(R, FH):
    R = sorted(R, key=lambda r: (r["label"] == TIE, -r["work"]["gm"]))
    n = len(R)
    FW = WBR
    fig = st.new_fig(FW, FH)
    st.letter(fig, "b")
    x0, val_w, gap = 0.03, 0.52, 0.03
    ax_w = (FW - x0 - 2 * val_w - gap) / 2
    y0, y1 = 0.31, FH - 0.62
    hgt = y1 - y0
    xs = [x0, x0 + ax_w + val_w + gap]
    axs = [st.ax_in(fig, xx, y0, ax_w, hgt) for xx in xs]
    pitch = hgt / n
    STIFF, CRAX = GREY_M, GREY_D
    for i in range(0, n, 2):
        yt_ = y1 - i * pitch
        fig.patches.append(Rectangle((0.0, (yt_ - pitch) / FH), 1.0, pitch / FH, transform=fig.transFigure,
                                     fc=PAPER, ec="none", zorder=0))
    YD, YF = 0.06, 0.31                           # in-row offsets (row units): deterministic diamond, field line
    for a, k, name, xx in zip(axs, ("work", "peak_load"), ("work W", "peak load P"), xs):
        a.patch.set_alpha(0)
        a.set_zorder(2)
        a.set_xscale("log")
        a.set_xlim(0.78, 6.0)
        a.set_ylim(n - 0.5, -0.5)
        a.set_xticks([1, 2, 4])
        a.set_xticklabels(["1", "2", "4"])
        a.xaxis.set_minor_locator(NullLocator())
        a.tick_params(axis="x", labelsize=B8, length=2.5, pad=1.5)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        st.text_in(fig, xx, y1 + 0.03, name, fontsize=TT, va="bottom")
        for i, r in enumerate(R):
            q = r[k]
            tie = r["label"] == TIE
            col = TIEGREY if tie else CRAX
            a.plot([1, 1], [i - 0.10, i + 0.5], color=STIFF, lw=1.0, zorder=1, solid_capstyle="butt")
            for gx in (2, 3, 4, 5):
                a.plot([gx, gx], [i - 0.10, i + 0.5], color=RULE, lw=0.5, zorder=0, solid_capstyle="butt")
            yf, yd = i + YF, i + YD
            a.plot([q["fields"].min(), q["fields"].max()], [yf, yf], color=col, lw=0.9, alpha=0.45, zorder=2,
                   solid_capstyle="round")
            a.plot(q["fields"], [yf] * 4, "o", ms=2.8, color=col, alpha=0.65, mew=0, zorder=3)
            a.plot([q["gm"]], [yf], "o", ms=5.6, color=col, mec="white", mew=0.8, zorder=5)
            a.plot([q["det"]], [yd], "D", ms=3.4, mfc="white", mec=col, mew=0.9, zorder=4)
            yv = y1 - (i + 0.5 + 0.5 * (YD + YF)) * pitch
            tv = st.text_in(fig, xx + ax_w + 0.04, yv, f"×{q['gm']:.2f}", fontsize=B8, va="center", fontweight=BOLD)
            fig.canvas.draw()
            x_end = tv.get_window_extent().x1 / fig.dpi
            st.text_in(fig, x_end + 0.04, yv, f"{q['wins']}/4", fontsize=B7, va="center")
            if tie:
                a.text(max(q["fields"].max(), q["det"]) * 1.12, yf, "tie", fontsize=B8, ha="left", va="center",
                       fontweight=BOLD)
            NUM["b"].setdefault(r["label"], {"recipe": r["recipe"]})[k] = {
                "gm": round(q["gm"], 2), "wins": q["wins"], "det": round(q["det"], 4),
                "fields": [round(float(v), 4) for v in q["fields"]]}
    for i, r in enumerate(R):                       # name line of each row: the problem
        yn = y1 - i * pitch - 0.24 * pitch
        st.text_in(fig, 0.03, yn, r["label"], fontsize=B8, va="center")
    st.text_in(fig, FW / 2, 0.0, "CRAX twin ÷ SIMP twin  (log scale)", fontsize=B8, ha="center", va="bottom")
    hs = [Line2D([], [], ls="none", marker="o", ms=5.6, color=CRAX, mec="white", mew=0.8),
          Line2D([], [], ls="none", marker="D", ms=3.4, mfc="white", mec=CRAX, mew=0.9),
          Line2D([], [], ls="none", marker="none"),
          Line2D([], [], ls="none", marker="o", ms=2.8, color=CRAX, alpha=0.65, mew=0),
          Line2D([], [], color=STIFF, lw=1.0)]
    fig.legend(hs, ["geo-mean of 4 fields", "deterministic", "n/4: fields won", "each field", "SIMP twin (= 1)"],
               loc="upper left", bbox_to_anchor=(IND / FW, 1.0), ncol=2, frameon=False, fontsize=B8,
               handlelength=1.1, columnspacing=0.8, handletextpad=0.35, borderaxespad=0, labelspacing=0.25)
    st.check_bounds(fig, "b")
    return st.save_panel(fig, NAME, "b")


# ------------------------------------------------------------------ (c) gallery
GALLERY = [("CRAX, fracture-optimized", ["crax_wu", "crax_wu_lv", "crax_womega", "crax_mwomega"]),
           ("SIMP, stiffness-optimal", ["simp_ku", "simp_ku_lv", "simp_komega"]),
           ("canonical cells", ["running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam"])]
LCH = {"crax_wu": 1.64, "crax_wu_lv": 1.64, "crax_womega": 1.64, "crax_mwomega": 0.10}   # l_ch / L of optimization


def gallery_cell(k):
    """the cell as certified and its solid fraction (the divisor of specific values)"""
    if k == "simp_ku_lv":
        # the certification re-projects the stored binary design (mean 0.3528) to this structure (0.3504)
        img = np.load(st.DESIGNS / k / "evaluated_structure.npy").astype(float)
        vol = float(img.mean())
        assert abs(vol - 0.3504) < 1e-4, vol
        return img, vol, f"designs/{k}/evaluated_structure.npy"
    img = st.design_cell(k)
    vol = st.specific_divisor(k)
    assert abs(float(img.mean()) - vol) < 6e-4, (k, img.mean(), vol)
    return img, vol, f"designs/{k}/"


def panel_c():
    FW, FH = st.FULL_W, HC
    fig = st.new_fig(FW, FH)
    st.letter(fig, "c")
    B = st.Box(fig)
    ntile = sum(len(k) for _, k in GALLERY)
    gap, ggap, x0 = 0.065, 0.10, 0.26
    t = (FW - x0 - (ntile - 1) * gap - 2 * ggap - 0.02) / ntile
    y0 = 0.33
    ya = y0 + t / 2
    fig.add_artist(FancyArrowPatch((0.03 / FW, ya / FH), (0.22 / FW, ya / FH), transform=fig.transFigure,
                                   arrowstyle="<|-|>,head_length=2.6,head_width=1.4", color=TXT, lw=0.7, shrinkA=0,
                                   shrinkB=0))
    B.text(0.125, ya + 0.06, "$x$", fontsize=B8, color=TXT, ha="center", va="bottom")
    x = x0
    lch_x = {}
    for gname, keys in GALLERY:
        xg0 = x
        for k in keys:
            img, vol, path = gallery_cell(k)
            nm = st.label(k)
            if " " in nm and not nm.startswith(("CRAX", "SIMP")):             # two-word names on two lines
                nm = nm.replace(" ", "\n", 1)
            assert not np.any((img > 0.05) & (img < 0.95)), k
            win = img
            if img.shape[0] != img.shape[1]:                     # regular hexagon: 1 x sqrt3 cell -> centred window
                r0 = (img.shape[0] - img.shape[1]) // 2
                win = img[r0:r0 + img.shape[1], :]
            ax = B.ax(x, y0, t, t)
            ax.imshow(**st.hi(ax, win, extent=(0, 1, 0, 1)), cmap=DESIGN, vmin=0, vmax=1, origin="lower",
                      aspect="auto")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            st.tile_axes(ax, lw=0.6)
            B.text(x + t / 2, y0 - 0.035, nm, fontsize=7.5, color=st.color(k), ha="center", va="top",
                   linespacing=1.0)                                     # dense row of eleven names: 7.5 pt
            if k in LCH:
                lch_x.setdefault(LCH[k], []).append(x)
            NUM["c"][st.label(k)] = {"solid_fraction": vol, "cell": path,
                                     **({"lch_over_L": LCH[k]} if k in LCH else {})}
            x += t + gap
        xg1 = x - gap
        B.hline(xg0, xg1, y0 + t + 0.06, color=RULE, lw=0.8)
        B.text(xg0, y0 + t + 0.09, gname, fontsize=TT, color=TXT, ha="left", va="bottom")
        x += ggap
    yl = y0 - 0.035 - 0.175            # Irwin length of the optimization under the CRAX names
    for v, xsl in lch_x.items():
        xa, xb = min(xsl) + 0.02, max(xsl) + t - 0.02
        if len(xsl) > 1:
            B.hline(xa, xb, yl, color=TXT, lw=0.6)
            for xe in (xa, xb):
                fig.lines.append(Line2D([xe / FW] * 2, [(yl - 0.025) / FH, (yl + 0.025) / FH],
                                        transform=fig.transFigure, color=TXT, lw=0.6))
        B.text((xa + xb) / 2, yl, f"$\\ell_{{\\mathrm{{ch}}}}/L$ = {v:.2f}", fontsize=7.5, color=TXT, ha="center",
               va="center", bbox=dict(fc="white", ec="none", pad=1.0) if len(xsl) > 1 else None)
    st.check_bounds(fig, "c")
    return st.save_panel(fig, NAME, "c")


# ------------------------------------------------------------------ (d) paired uniaxial forest
RB90 = ds.RB90


def dkey(lab):
    """palette key of a reference (running bond at phi = 90 deg takes running bond's colour and name)"""
    return ds.RB90_DESIGN if lab == RB90 else lab


def dname(lab):
    names = {RB90: "running bond, phi = 90 deg", "running_bond": "running bond, phi = 0 deg"}
    return names[lab] if lab in names else st.label(lab)


def pct_tick(v, _=None):
    r = (v - 1) * 100
    return "0" if abs(r) < 1e-9 else f"{r:+.0f}".replace("-", "−")


def panel_d(D):
    """dots: CRAX-WU ÷ reference (95 % CI, Holm); open diamonds: CRAX-WU-LV ÷ reference"""
    FW, FH = WD, HR3
    fig = st.new_fig(FW, FH)
    st.letter(fig, "d")
    B = st.Box(fig)
    WU, LV = "crax_wu", "crax_wu_lv"
    REFS = ds.REFS8                                       # running bond at phi = 0 and 90 deg
    JW, JL = D["J"][WU], D["J"][LV]
    PK = ds.peak_statistics(WU, D, refs=REFS)
    keys = sorted(D["uni"][WU]["w"])
    aw = np.array([D["uni"][WU]["w"][q] for q in keys])
    ap = np.array([D["uni"][WU]["p"][q] for q in keys])
    lab_w, cgap = 1.45, 0.10
    ax_w = (FW - lab_w - 2 * cgap - 0.02) / 3
    yb, yt = 0.50, FH - 0.70
    ys = {lab: -i for i, lab in enumerate(REFS)}
    cols = [("mean", "mean specific\nwork"), ("cvar50", "CVaR$_{0.5}$ of\nspecific work"),
            ("peak", "mean specific\npeak stress")]
    XLIM = {"mean": ((0.38, 4.5), [0.5, 1, 2], [4]), "cvar50": ((0.5, 2.9), [1, 2], [1.5, 2.5]),
            "peak": ((0.42, 2.9), [0.5, 1, 2], [1.5])}
    acol, ocol = st.color(WU), st.color(LV)
    jit = np.random.default_rng(7).uniform(-0.17, 0.17, size=48)
    ylo, yhi = -len(REFS) + 0.45, 1.25
    for c, (m, title) in enumerate(cols):
        x = lab_w + c * (ax_w + cgap)
        a = B.ax(x, yb, ax_w, yt - yb)
        (x_lo, x_hi), ticks, grid2 = XLIM[m]
        a.set_xscale("log")
        a.set_xlim(x_lo, x_hi)
        a.set_ylim(ylo, yhi)
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(pct_tick))
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        for v in ticks + grid2:
            if v != 1:
                a.axvline(v, color=RULE, lw=0.6, zorder=0)
        a.axvline(1, color=MUTE, lw=1.3, zorder=1)
        for i, lab in enumerate(REFS):
            if i % 2 == 0:
                a.axhspan(ys[lab] - 0.5, ys[lab] + 0.5, color=PAPER, lw=0, zorder=0)
        a.text(0.94, 0.85, "← ref.", fontsize=B7, color=TXT, ha="right", va="center")
        a.text(1.07, 0.85, "CRAX →", fontsize=B7, color=TXT, ha="left", va="center")
        B.text(x, yt + 0.05, title, fontsize=TT, color=TXT, ha="left", va="bottom", linespacing=1.05)
        for lab in REFS:
            y = ys[lab]
            paired = lab != "regular_hexagon"
            if m == "peak":
                s = PK[lab]
                rel, ci, p = s["rel"], s["ci"], s["p_holm"]
                dia = JL["refs"][lab]["peak_rel"]
                ratios = ap / np.array([D["uni"][lab]["p"][q] for q in keys]) if paired else None
            else:
                s = JW["refs"][lab]["vs_anchor"][m]
                rel, ci, p = s["rel"], s["ci"], s["p_holm"]
                dia = JL["refs"][lab]["vs_anchor"][m]["rel"]
                ratios = aw / np.array([D["uni"][lab]["w"][q] for q in keys]) if (paired and m == "mean") else None
            res = p < 0.05
            col = acol if res else TIEGREY
            if ratios is not None:
                assert x_lo < ratios.min() and ratios.max() < x_hi, (lab, m)
                a.scatter(ratios, y - 0.06 + jit, s=3.0, color=acol, lw=0, zorder=2, alpha=0.30)
            assert x_lo < 1 + ci[0] and 1 + ci[1] < x_hi and x_lo < 1 + dia < x_hi, (lab, m)
            halo = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
            a.plot([1 + ci[0], 1 + ci[1]], [y - 0.06] * 2, color=col, lw=2.2, solid_capstyle="butt", zorder=3,
                   path_effects=halo)
            for xv in (1 + ci[0], 1 + ci[1]):
                a.plot([xv, xv], [y - 0.06 - 0.20, y - 0.06 + 0.20], color=col, lw=0.9, zorder=3,
                       path_effects=[pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
            a.plot([1 + rel], [y - 0.06], "o", ms=3.3, color=col, mec="white", mew=0.6, zorder=4)
            a.plot([1 + dia], [y + 0.30], "D", ms=3.4, mfc="white", mec=ocol, mew=0.9, zorder=4)
            NUM["d"].setdefault(dname(lab), {})[m] = {
                "rel": float(rel), "ci95": list(map(float, ci)), "p_holm": float(p), "resolved": bool(res),
                "crax_wu_lv_rel": float(dia)}
        a.tick_params(axis="x", pad=1.5)
    for lab in REFS:                                                    # row labels
        y = ys[lab]
        yy = yb + (y - ylo) / (yhi - ylo) * (yt - yb)
        nm = st.label(dkey(lab)) + ("‡" if lab == "regular_hexagon" else "") + \
            {RB90: ", $\\phi$ = 90°", "running_bond": ", $\\phi$ = 0°"}.get(lab, "")
        B.marker(0.05, yy - 0.012, marker=MK_DESIGN, ms=MS_DESIGN * 0.95, mfc=st.color(dkey(lab)), mec="white",
                 mew=0.4)
        B.text(0.14, yy, nm, fontsize=B8, color=st.color(dkey(lab)), ha="left", va="center")
    B.text(lab_w + 1.5 * ax_w + cgap, 0.13, "CRAX advantage over reference (%, log scale)", fontsize=B8, color=TXT,
           ha="center", va="bottom")
    B.text(lab_w + 1.5 * ax_w + cgap, 0.0, "← reference better · CRAX better →", fontsize=B7, color=TXT,
           ha="center", va="bottom")
    rend = fig.canvas.get_renderer()
    rows_l = [[("o", acol, "white", 3.3, "CRAX-WU ÷ reference, 95 % CI"),
               ("o", (acol, 0.30), "none", 2.6, "each realization")],
              [("o", TIEGREY, "white", 3.3, "not resolved (Holm P ≥ 0.05)"),
               ("D", "white", ocol, 3.4, "CRAX-WU-LV ÷ reference")]]
    for r_, items in enumerate(rows_l):
        yl = FH - 0.075 - 0.17 * r_
        x = IND + 0.10
        for mk, fc, ec, ms, txt in items:
            if mk == "o" and fc in (acol, TIEGREY):
                B.hline(x - 0.07, x + 0.07, yl, color=fc, lw=2.2, solid_capstyle="butt")
            B.marker(x, yl, marker=mk, ms=ms, mfc=fc, mec=ec, mew=0.8 if mk == "D" else 0.6)
            t_ = B.text(x + 0.12, yl, txt, fontsize=B8, color=TXT, ha="left", va="center")
            x += 0.12 + t_.get_window_extent(rend).width / fig.dpi + 0.28
    st.check_bounds(fig, "d")
    return st.save_panel(fig, NAME, "d")


# ------------------------------------------------------------------ (e) uniaxial scatter
# label anchors in data units (work x 1e-3, stress): (x, y, ha, leader?)
LBL_E = {"crax_wu": (0.788, 0.1500, "right", False), "crax_wu_lv": (0.845, 0.0995, "center", True),
         "squashed_honeycomb": (0.800, 0.1385, "center", True), "regular_hexagon": (0.625, 0.1000, "center", True),
         "simp_komega": (0.553, 0.1335, "center", False), "running_bond": (0.700, 0.0790, "right", False),
         RB90: (0.700, 0.1840, "right", False),
         "voronoi_foam": (0.430, 0.1015, "center", False), "simp_ku": (0.722, 0.2570, "center", False),
         "simp_ku_lv": (0.630, 0.2140, "center", False)}


def panel_e(D):
    FW, FH = WE, HR3
    fig = st.new_fig(FW, FH)
    st.letter(fig, "e")
    x0, y0 = 0.47, 0.38
    a = st.ax_in(fig, x0, y0, FW - x0 - 0.04, FH - 0.12 - y0)
    a.set_xlabel("specific work ($\\times 10^{-3}$)", fontsize=B8, labelpad=2)
    a.set_ylabel("specific peak stress", fontsize=B8, labelpad=3)
    a.grid(True, color=RULE, lw=0.5, zorder=0)
    a.set_axisbelow(True)
    U = dict(D["uni"])
    U[RB90] = dict(D["uni"][RB90], phi=90)                  # running bond along its bricks
    U["running_bond"] = dict(D["uni"]["running_bond"], phi=0)   # and across them: both shown (2026-11-10)
    LABS = list(ds.UNI) + [RB90]
    for k in LABS:
        u, col = U[k], st.color(dkey(k))
        behind = k == "squashed_honeycomb"
        a.errorbar([1e3 * u["mw"]], [u["mp"]], xerr=[[1e3 * (u["mw"] - u["ciw"][0])], [1e3 * (u["ciw"][1] - u["mw"])]],
                   yerr=[[u["mp"] - u["cip"][0]], [u["cip"][1] - u["mp"]]], fmt=MK_DESIGN, ms=MS_DESIGN, color=col,
                   ecolor=col, elinewidth=0.6 if behind else 0.9, capsize=1.6, capthick=0.6 if behind else 0.9,
                   mec="white", mew=0.5, zorder=2 if behind else 3)
        tx, ty, ha, lead = LBL_E[k]
        name = st.label(dkey(k)) + f"\n$\\phi$ = {u['phi']}°" if "phi" in u else st.label(dkey(k))
        a.annotate(name, (1e3 * u["mw"], u["mp"]), xytext=(tx, ty), textcoords="data", ha=ha,
                   va="center", fontsize=B8, color=col,
                   arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.5, shrinkA=1.5, shrinkB=3.5) if lead else None,
                   zorder=5)
        NUM["e"][st.label(dkey(k)) + (", phi = 90 deg" if k == RB90 else "")] = {"mean_specific_work": u["mw"], "ci95_work": list(map(float, u["ciw"])),
                                 "mean_specific_peak_stress": u["mp"], "ci95_peak": list(map(float, u["cip"])),
                                 "n": 48, "phi_deg": int(u.get("phi", 0))}
    # Pareto front of the plotted means (non-dominated set), behind the points
    pts = {k: (1e3 * U[k]["mw"], U[k]["mp"]) for k in LABS}
    front = sorted((k for k, (w_, p_) in pts.items()
                    if not any((w2 >= w_ and p2 >= p_) and (w2 > w_ or p2 > p_) for w2, p2 in pts.values())),
                   key=lambda k: pts[k][0])
    fx, fy = [pts[k][0] for k in front], [pts[k][1] for k in front]
    a.plot(fx, fy, color=TXT, lw=0.8, ls=(0, (3, 2)), zorder=1)
    xm, ym = fx[0] + 0.45 * (fx[1] - fx[0]), fy[0] + 0.45 * (fy[1] - fy[0])
    a.text(xm + 0.012, ym, "Pareto front", fontsize=B7, color=TXT, ha="left", va="center")
    NUM["e_pareto_front"] = [st.label(dkey(k)) + (", phi = 90 deg" if k == RB90 else "") for k in front]
    a.set_xlim(0.34, 0.935)
    a.set_ylim(0.06, 0.265)
    a.xaxis.set_major_locator(FixedLocator([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    a.yaxis.set_major_locator(FixedLocator([0.10, 0.15, 0.20, 0.25]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    a.tick_params(pad=1.5)
    st.check_bounds(fig, "e")
    return st.save_panel(fig, NAME, "e")


def check_twin_ratios():
    """b against data/reference_numbers/fig2_twin_ratios.csv"""
    msgs = []
    for r0 in ds.read_csv(st.DATA / "reference_numbers" / "fig2_twin_ratios.csv"):
        rec = NUM["b"][r0["problem"]]
        q = rec[r0["metric"]]
        if not (f"{float(r0['geo_mean_4_fields']):.2f}" == f"{q['gm']:.2f}" and int(r0["wins_of_4"]) == q["wins"]
                and r0["recipe"] == rec["recipe"]):
            msgs.append(f"{r0['problem']} {r0['metric']}")
    print("twin ratios vs data/reference_numbers/fig2_twin_ratios.csv:", "identical" if not msgs else msgs)


def main():
    st.apply(RC)
    R = twin_ratios()
    D = ds.certification_summary()
    pa, fh = panel_a(R)
    pb = panel_b(R, fh)
    pc = panel_c()
    pd = panel_d(D)
    pe_ = panel_e(D)
    check_twin_ratios()
    st.stack(NAME, [[(pa, 0), (pb, GAP)], [(pc, 0)], [(pd, 0), (pe_, GAP)]], gaps=[0.10, 0.10])
    st.write_numbers(NAME, NUM)


if __name__ == "__main__":
    main()
