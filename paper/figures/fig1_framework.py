#!/usr/bin/env python3
"""Fig. 1, the framework: (a) the optimization pipeline on one batch, (b) the periodic cell and the batch's four
disorder realizations, (c) the objective on that batch, (d) the exact-adjoint gradient check, (e) density histories of
the CRAX designs during optimization.

Data (no simulation is run here):
  a-c  data/optimization/crax_womega_batch_iteration200.npz: the physical density of the CRAX-WΩ optimization at
       iteration 200 (still grey) and one optimization batch simulated on it with the optimization protocol
       (4 realizations, 4 random load directions, 20 x 2 load steps to 2 % strain): strength fields, final damage,
       load histories, work per realization
  d    data/gradient_checks/exact_adjoint/S1.json ... S5.json: batch-work derivative predicted by the exact adjoint
       against central finite differences along three directions, at five design states; plotted as the discrepancy
       delta of SI Eq. S8
  e    data/optimization/continuation_frames.npz: density frames and the beta trace of each optimization

Output: out/fig1_framework.pdf / .png (panels in out/panels/fig1_framework/).
"""
import json

import matplotlib.transforms as mtrans
import numpy as np
from cmcrameri import cm as ccm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import style as st

NAME = "fig1_framework"
RC = {"xtick.major.pad": 2.0, "ytick.major.pad": 2.0}
TXT, RULE, NAVY, PAPER = st.TEXT, st.RULE, st.NAVY, st.PAPER
GREY_D, GREY_M, GREY_L = st.GREY_D, st.GREY_M, st.GREY_L
DESIGN, DAMAGE, GREYD = st.DESIGN, st.DAMAGE, st.GREYD
LIP = ccm.lipari                                  # strength multiplier fields
WORST, REST = GREY_D, "#a6a6a6"                   # the worst 2 of 4 realizations (set the objective) / the other two
FILL = "#e4e4e4"                                  # area under the stress-strain curve (W)
B8, B7, TT = st.BODY, st.SMALL, st.TITLE
BOLD = "bold"

GAP = 0.11                                        # in, between the row-2 panels
HA = 2.38                                         # row 1 height
H2 = 2.95                                         # row 2 height
WB, WC = 2.15, 2.00
WD = st.FULL_W - WB - WC - 2 * GAP
IND = st.LETTER_W
D_LEG2, D_TOP = 0.31, 1.02                        # (d) offset of the 2nd legend row; axes top below panel top


# ------------------------------------------------------------------ data
def load_batch():
    """the CRAX-WΩ batch at iteration 200: grey density, damage and strength grids, stress-strain curves, work, directions"""
    b = np.load(st.DATA / "optimization" / "crax_womega_batch_iteration200.npz")
    rho = np.asarray(b["rho"], float)                                   # (nely, nelx)
    el = lambda a: np.asarray(a, float).reshape(-1, 100, 100).transpose(0, 2, 1)   # element order -> grid
    strength, dmg = el(b["strength"]), el(b["final_damage"])
    strain = np.concatenate([[0.0], np.asarray(b["strain"])])
    curves = [(strain, np.concatenate([[0.0], r])) for r in np.asarray(b["reactions"])]
    return rho, dmg, curves, strength, np.asarray(b["work"]), np.asarray(b["angles_deg"])


def worst_mask(W, frac=0.5):
    """realizations that enter CVaR_frac (the lowest-work fraction of the batch)"""
    k = int(np.ceil(frac * len(W)))
    m = np.zeros(len(W), bool)
    m[np.argsort(W)[:k]] = True
    return m


# ------------------------------------------------------------------ drawing helpers
def dir_glyph(ax, ang_deg, xy=(0.83, 0.83), L=0.11, color="white", lw=1.3, halo=None):
    """double-headed arrow = uniaxial load direction (a direction and its opposite are the same load)"""
    t = np.deg2rad(ang_deg)
    dx, dy = L * np.cos(t), L * np.sin(t)
    for c, w in (((halo, lw + 1.6),) if halo else ()) + ((color, lw),):
        ax.annotate("", xy=(xy[0] + dx, xy[1] + dy), xytext=(xy[0] - dx, xy[1] - dy), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="<|-|>", color=c, lw=w, mutation_scale=6, shrinkA=0, shrinkB=0))


def rounded_path(pts, r):
    """polyline through pts with its interior corners rounded (radius r, data units)"""
    from matplotlib.path import Path
    pts = [np.asarray(p, float) for p in pts]
    verts, codes = [pts[0]], [Path.MOVETO]
    for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
        a = p1 - (p1 - p0) / np.linalg.norm(p1 - p0) * r
        b = p1 + (p2 - p1) / np.linalg.norm(p2 - p1) * r
        verts += [a, p1, b]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(pts[-1])
    codes.append(Path.LINETO)
    return Path(verts, codes)


def torus(ax, data, colors, elev=36, azim=-60, R0=2.0, r0=0.95, px=560, ss=3):
    """ray-traced torus (sphere tracing, orthographic view, Lambert + ambient light, ss x ss supersampling) with the
    cell mapped periodically onto it: u around the tube (rows), v around the ring (columns), cubic interpolation"""
    from scipy.ndimage import map_coordinates
    D = np.asarray(data, float)
    nu, nv = D.shape
    e, a_ = np.deg2rad(elev), np.deg2rad(azim)
    d = np.array([np.cos(e) * np.cos(a_), np.cos(e) * np.sin(a_), np.sin(e)])      # towards the camera
    right = np.array([-np.sin(a_), np.cos(a_), 0.0])
    up = np.cross(d, right)
    hw, hh = R0 + r0 + 0.05, (R0 + r0) * np.sin(e) + r0 * np.cos(e) + 0.05            # half extents on screen
    W_, H_ = px * ss, int(round(px * ss * hh / hw))
    sx, sy = np.meshgrid(np.linspace(-hw, hw, W_), np.linspace(hh, -hh, H_))
    o = sx[..., None] * right + sy[..., None] * up + 6.0 * d                            # ray origins
    t = np.zeros(sx.shape)
    hit = np.zeros(sx.shape, bool)
    for _ in range(160):                                                              # sphere tracing
        p = o - t[..., None] * d
        q = np.hypot(p[..., 0], p[..., 1]) - R0
        f = np.hypot(q, p[..., 2]) - r0
        hit |= f < 1e-4
        t = np.where(hit | (t > 12), t, t + f)
    p = o - t[..., None] * d
    rxy = np.hypot(p[..., 0], p[..., 1]) + 1e-12
    c = np.stack([R0 * p[..., 0] / rxy, R0 * p[..., 1] / rxy, np.zeros_like(rxy)], -1)
    n = p - c
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    U = np.mod(np.arctan2(p[..., 2], rxy - R0), 2 * np.pi)
    V = np.mod(np.arctan2(p[..., 1], p[..., 0]), 2 * np.pi)
    val = map_coordinates(D, [U / (2 * np.pi) * nu - 0.5, V / (2 * np.pi) * nv - 0.5], order=3, mode="grid-wrap")
    rgb = colors(np.clip(val, 0, 1))[..., :3]
    L = np.array([-0.45, -0.35, 0.82])
    L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(-1), 0, 1)
    rgb = rgb * (0.62 + 0.38 * lam)[..., None]
    img = np.concatenate([rgb * hit[..., None], hit[..., None].astype(float)], -1)       # premultiplied RGBA
    img = img.reshape(H_ // ss, ss, W_ // ss, ss, 4).mean(axis=(1, 3)) if H_ % ss == 0 else \
        img[: H_ - H_ % ss].reshape(H_ // ss, ss, W_ // ss, ss, 4).mean(axis=(1, 3))
    a = img[..., 3:]
    img[..., :3] = np.where(a > 0, img[..., :3] / np.maximum(a, 1e-9), 1.0)
    ax.imshow(np.clip(img, 0, 1), interpolation="none", resample=False, extent=[-hw, hw, -hh, hh])
    ax.set_aspect("equal")
    ax.set_axis_off()


# ------------------------------------------------------------------ (a) pipeline
def panel_a(rho, dmg, curves, Sf, W, ang):
    FW, FH = st.FULL_W, HA
    YM = 100 * FH / FW                                              # isotropic units: 1 unit = FW / 100 in
    fig = st.new_fig(FW, FH)
    ax0 = fig.add_axes([0, 0, 1, 1])
    ax0.set_xlim(0, 100)
    ax0.set_ylim(0, YM)
    ax0.axis("off")
    w = hgt = 14.5
    step = 20.5
    xs = [0.75 + k * step for k in range(5)]
    y0 = 11.2
    CARDS = (2.1, 1.4, 0.7)
    titles = ["design", "disorder", "fracture", "response", "objective"]
    subs = [r"grey density $\rho(\mathbf{x})$" + "\nmid-optimization", "correlated strength\nand toughness fields",
            "phase-field cohesive\ndamage (arrow: load)", r"work $W$ = area under" + "\nthe stress–strain curve",
            r"CVaR$_{0.5}$: mean of the" + "\nworst 2 of 4 realizations"]
    axs = []
    for k, x in enumerate(xs):
        if k in (1, 2, 3):
            for off in CARDS:
                ax0.add_patch(Rectangle((x + off, y0 + off * 1.3), w, hgt, fc=PAPER, ec=RULE, lw=0.7, zorder=1))
        a = fig.add_axes([x / 100, y0 / YM, w / 100, hgt / YM], zorder=3)
        axs.append(a)
        ax0.text(x, y0 + hgt + CARDS[0] * 1.3 + 0.8, titles[k].upper(), fontsize=TT, color=NAVY, fontweight=BOLD,
                 va="bottom")
        ax0.text(x, y0 - 2.5, subs[k], fontsize=B8, color=TXT, va="top", linespacing=1.2)
    axs[0].imshow(**st.hi(axs[0], rho), cmap=DESIGN, origin="lower", vmin=0, vmax=1)
    st.tile_axes(axs[0])
    axs[1].imshow(**st.hi(axs[1], Sf[0]), cmap=LIP, origin="lower", vmin=0.5, vmax=2.0)
    st.tile_axes(axs[1])
    axs[2].imshow(**st.hi(axs[2], rho), cmap=GREYD, origin="lower", vmin=0, vmax=1)
    axs[2].imshow(**st.hi(axs[2], np.clip(dmg[0], 0, 1)), cmap=DAMAGE, origin="lower", vmin=0, vmax=1)
    st.tile_axes(axs[2])
    dir_glyph(axs[2], ang[0], xy=(0.84, 0.82), L=0.12, color=NAVY, lw=1.4, halo="white")
    # response card: the curve sits inset on a framed card so that its axis labels (stress, strain) fit on the card face
    ax0.add_patch(Rectangle((xs[3], y0), w, hgt, fc="white", ec=RULE, lw=0.8, zorder=2))
    a = axs[3]
    a.set_position([(xs[3] + 2.4) / 100, (y0 + 2.2) / YM, (w - 3.2) / 100, (hgt - 3.0) / YM])
    a.patch.set_alpha(0)
    u, f = curves[0]
    a.fill_between(u, 0, f, color=FILL, lw=0)
    a.plot(u, f, color=NAVY, lw=1.2)
    a.set_xlim(0, u.max())
    a.set_ylim(0, f.max() * 1.12)
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel("strain", fontsize=B8, color=TXT, labelpad=2)
    a.set_ylabel("stress", fontsize=B8, color=TXT, labelpad=2)
    a.text(0.30, 0.22, "W", transform=a.transAxes, fontsize=11, color=NAVY, fontweight=BOLD)
    a = axs[4]
    wm = worst_mask(W)
    cv = float(W[wm].mean())
    a.bar(np.arange(4), W * 1e5, width=0.66, color=[WORST if m_ else GREY_L for m_ in wm], lw=0)
    a.axhline(cv * 1e5, color=TXT, lw=1.0, ls=(0, (2, 1.5)))
    j = int(np.argmin(W))
    a.text(j, cv * 1e5 + W.max() * 1e5 * 0.015, "CVaR", fontsize=B8, color=TXT, va="bottom", ha="center")
    a.set_xticks(range(4))
    a.set_xticklabels(["1", "2", "3", "4"], fontsize=B8)
    a.tick_params(length=0, pad=1)
    a.set_yticks([])
    a.set_ylim(0, W.max() * 1e5 * 1.22)
    a.set_xlim(-0.6, 3.6)
    a.text(0.03, 0.97, "W per realization", transform=a.transAxes, fontsize=B8, color=TXT, va="top")
    yc, L = y0 + hgt / 2, 2.4
    for k in range(4):
        g0 = xs[k] + w + (CARDS[0] if k in (1, 2, 3) else 0.0)
        c = (g0 + xs[k + 1]) / 2
        ax0.add_patch(FancyArrowPatch((c - L / 2, yc), (c + L / 2, yc),
                                      arrowstyle="-|>,head_length=0.45,head_width=0.22", mutation_scale=10,
                                      color=NAVY, lw=1.1, shrinkA=0, shrinkB=0, zorder=4, capstyle="butt",
                                      joinstyle="miter"))
    ax0.text(50, YM - 0.3, "forward pass: every load step, every realization", ha="center", va="top", fontsize=B8,
             color=NAVY)
    ytop, yb = 4.1, 1.45
    xo, xd = xs[4] + w / 2, xs[0] + w / 2
    ax0.add_patch(FancyArrowPatch(path=rounded_path([(xo, ytop), (xo, yb), (xd, yb), (xd, ytop)], 1.1),
                                  arrowstyle="-|>,head_length=0.45,head_width=0.22", mutation_scale=10, color=TXT,
                                  lw=1.1, shrinkA=0, shrinkB=0, zorder=4, capstyle="butt", joinstyle="round"))
    ax0.text(50, yb, r"adjoint pass  $\partial\,$CVaR$/\partial\rho$: implicit linear solves, straight-through damage "
             "update, backward through the load history", ha="center", va="center", fontsize=B8, color=TXT,
             bbox=dict(fc="white", ec="none", pad=1.6), zorder=5)
    st.letter(fig, "a")
    st.check_bounds(fig, "a")
    return st.save_panel(fig, NAME, "a")


# ------------------------------------------------------------------ (b) periodic cell, torus, realizations
def panel_b(rho, Sf, ang):
    FW, FH = WB, H2
    fig = st.new_fig(FW, FH)
    st.letter(fig, "b")
    st.text_in(fig, IND, FH, "one cell, periodic in $x$ and $y$", fontsize=TT, va="top")
    t = 1.12                                                        # 3 x 3 tiling
    yt = FH - 0.25 - t
    a = st.ax_in(fig, 0.0, yt, t, t)
    big = np.tile(rho, (3, 3))
    a.imshow(**st.hi(a, big), cmap=LinearSegmentedColormap.from_list("t", ["#ffffff", "#9fb0c4"]), origin="lower",
             vmin=0, vmax=1)
    a.imshow(**st.hi(a, np.pad(rho, 100, constant_values=np.nan)), cmap=DESIGN, origin="lower", vmin=0, vmax=1)
    a.add_patch(Rectangle((99.5, 99.5), 100, 100, fill=False, ec=TXT, lw=1.2))
    st.tile_axes(a)
    tw = FW - t - 0.04                                              # torus, right of the tiling
    th = tw / 1.175
    a = st.ax_in(fig, t + 0.04, yt + t - th, tw, th)
    torus(a, rho, lambda D: DESIGN(np.clip(D, 0, 1)))
    st.text_in(fig, t + 0.04 + tw / 2, yt + t - th - 0.02, "torus: no constraint\nequations", ha="center", va="top",
               fontsize=B8, linespacing=1.15)
    yh = yt - 0.07                                                  # the batch
    st.text_in(fig, 0.0, yh, "the batch: 4 disorder realizations", fontsize=B8, va="top")
    ka = st.ax_in(fig, 0.0, yh - 0.255, 0.17, 0.08)
    ka.axis("off")
    ka.set_xlim(0, 1)
    ka.set_ylim(0, 1)
    ka.annotate("", xy=(1.0, 0.5), xytext=(0.0, 0.5), arrowprops=dict(arrowstyle="<|-|>", color=TXT, lw=1.0,
                mutation_scale=5.5, shrinkA=0, shrinkB=0))
    st.text_in(fig, 0.21, yh - 0.215, "load direction $\\theta$, random", fontsize=B8, va="center")
    st.text_in(fig, FW, yh - 0.215, "strength", fontsize=B8, ha="right", va="center")
    cbw = 0.43                                                      # colour-bar column (bar + ticks)
    g = 0.035
    s = (FW - cbw - 3 * g) / 4
    ys = yh - 0.35 - s
    for k in range(4):
        a = st.ax_in(fig, k * (s + g), ys, s, s)
        im = a.imshow(**st.hi(a, Sf[k]), cmap=LIP, origin="lower", vmin=0.5, vmax=2.0)
        st.tile_axes(a)
        a.text(0.07, 0.95, f"{k + 1}", transform=a.transAxes, fontsize=B8, color="white", va="top", fontweight=BOLD)
        dir_glyph(a, ang[k], xy=(0.68, 0.66), L=0.19, color="white", lw=1.2)
        st.text_in(fig, k * (s + g) + s / 2, ys - 0.03, f"{ang[k] % 180:.0f}°", fontsize=B8, ha="center", va="top")
    ca = st.ax_in(fig, FW - cbw + 0.06, ys, 0.06, s)
    cb = fig.colorbar(im, cax=ca, ticks=[0.5, 1.0, 1.5, 2.0])
    cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["0.5", "1", "1.5", "2"])
    cb.ax.tick_params(labelsize=B8, length=2, pad=1.5)
    st.text_in(fig, 0.0, ys - 0.23, "lognormal, Gaussian correlation length $0.15L$,\nCoV 0.25; toughness "
               "correlated (0.75)", fontsize=B7, va="top", linespacing=1.2)
    st.check_bounds(fig, "b")
    return st.save_panel(fig, NAME, "b")


# ------------------------------------------------------------------ (c) the objective on one batch
def panel_c(W, curves):
    FW, FH = WC, H2
    fig = st.new_fig(FW, FH)
    st.letter(fig, "c")
    wm = worst_mask(W)
    cv, mu = float(W[wm].mean()), float(W.mean())
    st.text_in(fig, IND, FH, "one optimization batch", fontsize=TT, va="top")
    st.text_in(fig, IND, FH - 0.185, "4 realizations, 4 random load\ndirections; shaded area = W", fontsize=B8,
               va="top", linespacing=1.15)
    x0, aw = 0.20, FW - 0.20 - 0.04
    a = st.ax_in(fig, x0, 1.17, aw, 1.21)
    for k in np.argsort(-W):
        u, f = curves[k]
        col = WORST if wm[k] else REST
        a.fill_between(u * 100, 0, f, color=col, alpha=0.10, lw=0)
        a.plot(u * 100, f, color=col, lw=1.4 if wm[k] else 1.0)
    # curve labels: the highest above its peak; the one highest at 1 % strain above its curve there; the other two
    # left of the shared rising branch at their peak heights, spread to one text height
    top = max(f.max() for _, f in curves)
    pk = sorted(range(4), key=lambda k: -curves[k][1].max())
    at1 = max(pk[1:], key=lambda k: float(np.interp(0.01, *curves[k])))
    rest, prev, ylab = [k for k in pk[1:] if k != at1], None, {}
    for k in rest:
        y = curves[k][1].max() if prev is None else min(curves[k][1].max(), prev - 0.10 * top)
        ylab[k] = prev = y
    for k in range(4):
        u, f = curves[k]
        j = int(np.argmax(f))
        kw = dict(fontsize=B8, color=TXT, fontweight=BOLD)
        if k == pk[0]:
            a.text(u[j] * 100 + 0.04, f[j], f"{k + 1}", va="bottom", **kw)
        elif k == at1:
            a.text(1.0, float(np.interp(0.01, u, f)) + 0.02 * top, f"{k + 1}", va="bottom", ha="center", **kw)
        else:
            xb = min(float(np.interp(ylab[k], g[:int(np.argmax(g)) + 1], v[:int(np.argmax(g)) + 1]))
                     for v, g in curves if g.max() >= ylab[k]) * 100       # leftmost rising branch at that height
            a.text(xb - 0.05, ylab[k], f"{k + 1}", va="center", ha="right", **kw)
    a.text(0.99, 0.98, "dark: worst 2 of 4,\nthey set the objective", transform=a.transAxes, fontsize=B8, color=TXT,
           ha="right", va="top", linespacing=1.15)
    a.set_xlim(0, 2.0)
    a.set_ylim(0, top * 1.15)
    a.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    a.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    a.set_xlabel("macroscopic strain (%)", fontsize=B8, labelpad=1)
    a.set_ylabel("macroscopic stress", fontsize=B8, labelpad=2)
    a.set_yticks([])
    a.tick_params(labelsize=B8, pad=1.5)
    b = st.ax_in(fig, x0, 0.37, aw, 0.40)
    lo, hi = W.min() * 1e5, W.max() * 1e5
    pad = (hi - lo) * 0.25
    b.set_xlim(lo - pad, hi + pad)
    b.set_ylim(-1, 1.75)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    for k in range(4):
        b.plot(W[k] * 1e5, 0, "o", ms=6.0, color=WORST if wm[k] else REST, mec="white", mew=0.8, zorder=3)
        b.text(W[k] * 1e5, 0.45, f"{k + 1}", fontsize=B8, color=TXT, ha="center", fontweight=BOLD)
    b.plot([cv * 1e5] * 2, [-0.8, 1.2], color=TXT, lw=1.2)
    b.plot([mu * 1e5] * 2, [-0.8, 1.2], color=TXT, lw=0.9, ls=(0, (2, 1.5)))
    b.text(cv * 1e5 + 0.05, 1.3, r"CVaR$_{0.5}$", fontsize=B8, color=TXT, ha="right", fontweight=BOLD)
    b.text(mu * 1e5 + 0.08, 1.3, "mean", fontsize=B8, color=TXT, ha="left")
    b.set_xlabel(r"absorbed work $W$  ($10^{-5}$)", fontsize=B8, labelpad=1)
    b.tick_params(labelsize=B8, pad=1.5)
    st.check_bounds(fig, "c")
    return st.save_panel(fig, NAME, "c")


# ------------------------------------------------------------------ (d) exact adjoint vs finite differences
D_ORDER = ("S5", "S4", "S2", "S3", "S1")          # start, mid-run stand-in, CRAX-WΩ x and y, CRAX-WU-LV
D_DIRS = ("exact_grad", "straight_through_grad", "random")   # adjoint, optimization (straight-through), random
D_MK = {"exact_grad": "o", "straight_through_grad": "s", "random": "^"}
D_MS = {"exact_grad": 5.0, "straight_through_grad": 4.4, "random": 5.2}
D_DODGE = {"exact_grad": -0.2, "straight_through_grad": 0.0, "random": 0.2}
D_X = {"S5": 0.0, "S4": 0.92, "S2": 1.9, "S3": 2.8, "S1": 4.05}   # grouped: stand-ins | CRAX-WΩ x, y | CRAX-WU-LV


def fd_discrepancy(rows):
    """SI Eq. S8: delta(v) = |g_ex . v - D(v)| / |D(g_ex / |g_ex|)| for each direction v, with D(v) the median over the
    three step sizes of the central difference of the exact forward map"""
    def fd_med(direction):
        v = sorted(r["fd_exact_forward"] for r in rows if r["direction"] == direction)
        return v[len(v) // 2]
    scale = abs(fd_med("exact_grad"))
    return {dn: abs(next(r["pred_exact_grad"] for r in rows if r["direction"] == dn) - fd_med(dn)) / scale
            for dn in D_DIRS}


def panel_d():
    D = {}
    for s in D_ORDER:
        d = json.loads((st.DATA / "gradient_checks" / "exact_adjoint" / f"{s}.json").read_text())
        D[d["id"]] = dict(fd_discrepancy(d["fd"]), beta=d["beta"])
    # marker shape = direction only; the design state is the column, labelled in its colour (the two states that are
    # not designs in neutral greys, the "start" label darker than its markers so that it stays legible)
    WO, WL = st.color("crax_womega"), st.color("crax_wu_lv")
    COL = {"S5": GREY_L, "S4": GREY_M, "S2": WO, "S3": WO, "S1": WL}
    LCOL = dict(COL, S5=GREY_M)
    FW, FH = WD, H2
    fig = st.new_fig(FW, FH)
    st.letter(fig, "d")
    st.text_in(fig, IND, FH, "is the adjoint gradient exact?", fontsize=TT, va="top")
    st.text_in(fig, IND, FH - 0.185, "error δ against finite differences", fontsize=B8, va="top")
    hs = {k: Line2D([], [], ls="none", marker=D_MK[k], ms=D_MS[k], color="#555555", mec="white", mew=0.5)
          for k in D_DIRS}
    kw = dict(fontsize=B8, title_fontsize=B8, frameon=False, handletextpad=0.35, borderaxespad=0, borderpad=0,
              handlelength=0.8, alignment="left")
    y_l = FH - 0.37
    fig.legend([hs["exact_grad"], hs["random"]], ["adjoint gradient", "random direction"], ncol=2,
               columnspacing=1.2, title="derivative along:", loc="upper left", bbox_to_anchor=(IND / FW, y_l / FH),
               **kw)
    fig.legend([hs["straight_through_grad"]], ["optimization (straight-through) gradient"], loc="upper left",
               bbox_to_anchor=(IND / FW, (y_l - D_LEG2) / FH), **kw)
    ax_x, ax_y = 0.42, 0.42
    ax_w = FW - ax_x - 0.17
    ax_h = FH - D_TOP - ax_y
    a = st.ax_in(fig, ax_x, ax_y, ax_w, ax_h)
    a.set_yscale("log")
    a.set_ylim(1e-4, 1e2)
    a.set_xlim(-0.45, 4.5)
    ex = [100 * D[s]["exact_grad"] for s in D_ORDER]
    a.axhspan(min(ex), max(ex), color="#ececec", lw=0, zorder=0)        # the adjoint-gradient range, all states
    a.text(4.5, max(ex) * 1.3, f"adjoint gradient, all states:\n{min(ex):.2f}–{max(ex):.1f} %", ha="right",
           va="bottom", fontsize=B7, color=TXT, linespacing=1.1)
    for s in D_ORDER:
        for dn in D_DIRS:
            a.plot(D_X[s] + D_DODGE[dn], 100 * D[s][dn], D_MK[dn], ms=D_MS[dn], color=COL[s], mec="white", mew=0.5,
                   zorder=3)
    a.yaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]))
    a.yaxis.set_major_formatter(FixedFormatter(["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"]))
    a.yaxis.set_minor_locator(NullLocator())
    a.tick_params(axis="y", labelsize=B8, length=2, pad=1.5)
    st.text_in(fig, ax_x - 0.045, ax_y + ax_h + 0.065, "δ (%)", fontsize=B8, ha="right", va="bottom")
    a.set_xticks([])
    # categorical x: column labels in the state colours; CRAX-WΩ's two loadings grouped under one name
    tr = mtrans.blended_transform_factory(a.transData, a.transAxes)
    dy1, dy2 = -0.05 / ax_h, -(0.05 + 0.155) / ax_h
    row1 = {"S5": "start", "S4": "mid-run", "S2": "x load", "S3": "y load", "S1": "x load"}
    for s in D_ORDER:
        a.text(D_X[s], dy1, row1[s], transform=tr, ha="center", va="top", fontsize=B8, color=LCOL[s])
    a.text(D_X["S4"], dy2, f"(β {D['S4']['beta']:.0f})", transform=tr, ha="center", va="top", fontsize=B8,
           color=LCOL["S4"])
    a.text(2.35, dy2, st.label("crax_womega"), transform=tr, ha="center", va="top", fontsize=B8, color=WO)
    yb = dy2 + 0.02 / ax_h
    a.plot([1.68, 3.02], [yb, yb], transform=tr, color=WO, lw=0.6, clip_on=False, solid_capstyle="butt")
    a.text(D_X["S1"], dy2, st.label("crax_wu_lv"), transform=tr, ha="center", va="top", fontsize=B8, color=WL)
    st.check_bounds(fig, "d")
    return st.save_panel(fig, NAME, "d"), D


# ------------------------------------------------------------------ (e) density histories
E_ROWS = [("crax_womega", 1.64), ("crax_wu", 1.64), ("crax_wu_lv", 1.64), ("crax_mwomega", 0.10)]
# every 15 iterations through the window where the networks form; None = the final iteration
E_ITERS = [1, 100, 150, 165, 180, 195, 210, 225, 240, 255, 300, None]
E_GAP = 0.065


def fmt_beta(b):
    return f"{b:.1f}" if b < 10 else f"{b:.0f}"


def panel_e():
    z = np.load(st.DATA / "optimization" / "continuation_frames.npz")
    FW = st.FULL_W
    lab_w, head, g = 1.20, 0.20, E_GAP
    t = (FW - lab_w - (len(E_ITERS) - 1) * g) / len(E_ITERS)          # tile size set by the width
    pitch = t + 0.145
    FH = head + len(E_ROWS) * pitch + 0.02
    fig = st.new_fig(FW, FH)
    st.letter(fig, "e")
    st.text_in(fig, IND, FH, "density histories", fontsize=TT, va="top")
    for c, it in enumerate(E_ITERS):
        x = lab_w + c * (t + g)
        st.text_in(fig, x + t / 2, FH, "final" if it is None else (f"it. {it}" if c == 0 else f"{it}"), fontsize=B8,
                   ha="center", va="top")
    for r, (k, lch) in enumerate(E_ROWS):
        its = [int(v) for v in z[f"{k}__iters"]]
        fr = z[f"{k}__frames"].astype(float)
        beta, tit = z[f"{k}__trace_beta"], z[f"{k}__trace_iteration"]
        assert tit[0] == 1 and np.all(np.diff(tit) == 1)
        last = int(tit[-1])
        ytile = FH - head - r * pitch - t
        st.text_in(fig, 0.0, ytile + t + 0.01, st.label(k), fontsize=B8, color=st.color(k), va="top")
        st.text_in(fig, 0.0, ytile + t - 0.15, f"$\\ell_{{\\mathrm{{ch}}}}/L$ = {lch:.2f}\n{last} iterations",
                   fontsize=B7, va="top", linespacing=1.15)
        for c, it in enumerate(E_ITERS):
            itv = last if it is None else it
            x = lab_w + c * (t + g)
            a = st.ax_in(fig, x, ytile, t, t)
            a.imshow(**st.hi(a, fr[its.index(itv)]), cmap=DESIGN, origin="lower", vmin=0, vmax=1)
            st.tile_axes(a)
            st.text_in(fig, x + t / 2, ytile - 0.015, f"$\\beta$ = {fmt_beta(float(beta[itv - 1]))}", fontsize=B7,
                       ha="center", va="top")
    st.check_bounds(fig, "e")
    return st.save_panel(fig, NAME, "e")


def main():
    st.apply(RC)
    rho, dmg, curves, Sf, W, ang = load_batch()
    pa = panel_a(rho, dmg, curves, Sf, W, ang)
    pb = panel_b(rho, Sf, ang)
    pc = panel_c(W, curves)
    pd, D = panel_d()
    pe = panel_e()
    st.stack(NAME, [[(pa, 0)], [(pb, 0), (pc, GAP), (pd, GAP)], [(pe, 0)]], gaps=[0.10, 0.10])
    ex = [100 * D[s]["exact_grad"] for s in D_ORDER]
    st.write_numbers(NAME, {"d": {"adjoint_error_along_gradient_pct": [min(ex), max(ex)],
                                  "delta_pct": {s: {dn: 100 * D[s][dn] for dn in D_DIRS} for s in D_ORDER}},
                            "b": {"angles_deg": [float(a % 180) for a in ang]},
                            "c": {"work": [float(w) for w in W], "cvar50": float(W[worst_mask(W)].mean())}})


if __name__ == "__main__":
    main()
