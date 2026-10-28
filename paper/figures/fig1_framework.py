#!/usr/bin/env python3
"""Fig. 1, the framework: (a) the optimization pipeline on one batch, (b) the periodic cell and the batch's four
disorder realizations, (c) the objective on that batch, (d) where the gradient adds material, with the gradient check,
(e) density histories of the CRAX designs during optimization.

Data (no simulation is run here):
  a-c  data/optimization/crax_womega_batch_iteration200.npz: the physical density of the CRAX-WΩ optimization at
       iteration 200 (still grey) and one optimization batch simulated on it with the optimization protocol
       (4 realizations, 4 random load directions, 20 x 2 load steps to 2 % strain): strength fields, final damage,
       load histories, work per realization
  d    data/optimization/crax_womega_batch_iteration200_sensitivity.npz (reproduce/batch_sensitivity.py): the
       exact-adjoint gradient of each realization's work with respect to the physical density on the batch of a-c,
       and that of CVaR_0.5 (the mean over the worst two), drawn as an isometric relief over the design; inset:
       data/gradient_checks/exact_adjoint/S1.json ... S5.json, the slope of the batch work along three directions at
       five design states, computed with the exact adjoint and with the straight-through gradient, against central
       finite differences
  e    data/optimization/continuation_frames.npz: density frames and the beta trace of each optimization

Output: out/fig1_framework.pdf / .png (panels in out/panels/fig1_framework/).
"""
import json

import numpy as np
from cmcrameri import cm as ccm
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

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
    ax0.text(50, YM - 0.3, "forward pass: linear elastic finite element method coupled with a phase-field cohesive "
             "damage model",
             ha="center", va="top", fontsize=B8, color=NAVY)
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


# ------------------------------------------------------------------ (d) where the gradient adds material
# gradient sign: green / purple, both clear of the white -> navy design plane and of the damage reds
GRAD_ADD, GRAD_REMOVE = "#4dac26", "#9b4fc8"
RELIEF_H = 0.30                                   # height of the largest |gradient|, in cell sides


# design states of the gradient check (SI S7.3) -> inset marker and key label
STATE_MARK = {"S1": ("o", "WU-LV"), "S2": ("s", "WΩ, x"), "S3": ("D", "WΩ, y"), "S4": ("^", "non-binary"),
              "S5": ("v", "early")}


def slope_rows():
    """(state, probe direction, finite-difference slope, exact-adjoint slope, straight-through slope) per state and
    probe direction: the median central difference over the three steps and the two gradients projected on the
    direction (SI S7.3)"""
    out = []
    for s in STATE_MARK:
        by = {}
        for r in json.loads((st.DATA / "gradient_checks" / "exact_adjoint" / f"{s}.json").read_text())["fd"]:
            by.setdefault(r["direction"], []).append(r)
        for direction, rows in by.items():
            v = sorted(r["fd_exact_forward"] for r in rows)
            out.append((s, direction, v[len(v) // 2], rows[0]["pred_exact_grad"],
                        rows[0]["pred_straight_through_grad"]))
    return out


def mark(fig, x, y, marker, **kw):
    """one legend marker at (x, y) inches of the figure"""
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([x / W], [y / H], marker=marker, ls="none", **kw))


def panel_d(rho, dmg):
    sens = np.load(st.DATA / "optimization" / "crax_womega_batch_iteration200_sensitivity.npz")
    gc, worst = sens["grad_cvar"], set(int(k) for k in sens["worst"])
    FW, FH = WD, H2
    fig = st.new_fig(FW, FH)
    st.letter(fig, "d")
    st.text_in(fig, IND, FH, "where the gradient adds material", fontsize=TT, va="top")
    st.text_in(fig, IND, FH - 0.185,
               "the batch of (a–c): final damage of each\nrealization (dark frames: the worst two)",
               fontsize=B8, va="top", linespacing=1.15)
    tw, tg, ty = 0.48, 0.10, 1.86
    for k in range(4):
        a = st.ax_in(fig, IND + k * (tw + tg), ty, tw, tw)
        a.imshow(**st.hi(a, rho), cmap=GREYD, origin="lower", vmin=0, vmax=1)
        a.imshow(**st.hi(a, np.clip(dmg[k], 0, 1)), cmap=DAMAGE, origin="lower", vmin=0, vmax=1)
        st.tile_axes(a)
        if k in worst:
            for sp in a.spines.values():
                sp.set_color(GREY_D)
                sp.set_linewidth(1.6)
        a.text(0.08, 0.93, f"{k + 1}", transform=a.transAxes, fontsize=B8, color=TXT, va="top", fontweight=BOLD)
    # the CVaR gradient as an isometric relief (height) over the flat design plane (white -> navy); the hue of a face
    # blends from the design to green (add) / purple (remove) with |gradient| (98th percentile = full hue)
    a = st.ax_in(fig, 0.0, -0.06, 1.62, 1.50, projection="3d", computed_zorder=False)
    n = rho.shape[0]
    c = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(c, c)
    Z = gc / np.abs(gc).max() * RELIEF_H
    w = np.clip(np.abs(gc) / np.percentile(np.abs(gc), 98), 0, 1)[..., None]
    hue = np.where(gc[..., None] > 0, to_rgb(GRAD_ADD), to_rgb(GRAD_REMOVE))
    fc = np.concatenate([DESIGN(np.clip(rho, 0, 1))[..., :3] * (1 - w) + hue * w, np.ones((n, n, 1))], axis=-1)
    fc[:-1, :-1] = 0.25 * (fc[:-1, :-1] + fc[1:, :-1] + fc[:-1, 1:] + fc[1:, 1:])  # face = mean of its 4 corners
    a.set_proj_type("ortho")
    a.view_init(elev=np.degrees(np.arctan(1 / np.sqrt(2))), azim=-45)          # isometric; x to the lower right
    edge = dict(color=GREY_L, lw=0.6)
    a.plot([0, 0, 1], [0, 1, 1], [0, 0, 0], zorder=1, **edge)                    # back edges, behind the relief
    a.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=True,
                   lightsource=LightSource(azdeg=315, altdeg=50), rasterized=True, zorder=2)
    a.plot([0, 1, 1], [0, 0, 1], [0, 0, 0], zorder=3, **edge)                    # front edges
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_zlim(-RELIEF_H, RELIEF_H)
    a.set_box_aspect((1, 1, 2 * RELIEF_H))
    a.set_axis_off()
    st.text_in(fig, IND, 1.74, r"height: ∂CVaR$_{0.5}$/∂ρ" + "\nplane: the design ρ", fontsize=B8, va="top",
               linespacing=1.15)
    for x, mk, col, lab in ((IND, "^", GRAD_ADD, "add"), (IND + 0.40, "v", GRAD_REMOVE, "remove material")):
        mark(fig, x + 0.05, 1.43, mk, ms=5.5, color=col, mew=0)   # markers, not glyphs: all text stays black
        st.text_in(fig, x + 0.13, 1.43, lab, fontsize=B7, va="center")
    # inset: slope along each probe direction computed by the two gradients against finite differences; colour = the
    # gradient, filled = along one of the two gradients, open = a random direction, shape = design state
    iw = 0.74
    ix, iy = FW - iw - 0.05, 0.95
    a = st.ax_in(fig, ix, iy, iw, iw)
    lo, hi = 1e-7, 4e-3
    a.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=0.7, zorder=1)
    for state, direction, fd, p_ex, p_st in slope_rows():
        mk = STATE_MARK[state][0]
        for p, col in ((p_ex, NAVY), (p_st, GREY_M)):
            x_, y_ = abs(fd), float(np.clip(abs(p), lo * 1.1, hi))
            if direction == "random":
                a.plot(x_, y_, mk, ms=3.4, mfc="white", mec=col, mew=0.8, zorder=3)
            else:
                a.plot(x_, y_, mk, ms=3.4, color=col, mec="white", mew=0.4, zorder=3)
            if np.sign(p) != np.sign(fd):
                a.plot(x_, y_, "x", ms=6.5, mew=0.6, color=TXT, zorder=2)      # behind: arms stick out of the marker
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xticks([1e-6, 1e-4])
    a.set_yticks([1e-6, 1e-4])
    a.minorticks_off()
    a.tick_params(labelsize=B7, length=2, pad=1)
    a.set_xlabel("finite difference", fontsize=B7, labelpad=1)
    st.text_in(fig, ix - 0.27, iy + iw + 0.05, "computed slope", fontsize=B7, va="bottom")
    kx = ix - 0.33
    for k, (kw, lab) in enumerate(((dict(marker="o", color=NAVY, mec="white", mew=0.4), "exact adjoint"),
                                   (dict(marker="o", color=GREY_M, mec="white", mew=0.4), "optimization gradient"),
                                   (dict(marker="o", mfc="white", mec=TXT, mew=0.8), "random direction"),
                                   (dict(marker="x", color=TXT, mew=0.6, ms=5.5), "wrong sign"))):
        y = 0.62 - 0.12 * k
        mark(fig, kx + 0.05, y, **{"ms": 3.4, **kw})
        st.text_in(fig, kx + 0.13, y, lab, fontsize=B7, va="center")
    # key of the design states (shapes of the inset)
    for k, (mk, lab) in enumerate(STATE_MARK.values()):
        x, y = IND + (0.00, 0.49, 0.98, 0.00, 0.67)[k], (0.16, 0.16, 0.16, 0.05, 0.05)[k]
        mark(fig, x + 0.05, y, marker=mk, ms=3.4, color=TXT, mew=0)
        st.text_in(fig, x + 0.13, y, lab, fontsize=B7, va="center")
    st.check_bounds(fig, "d")
    return st.save_panel(fig, NAME, "d", pdf_dpi=600), sens         # the relief is rasterized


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
    pd, sens = panel_d(rho, dmg)
    pe = panel_e()
    st.stack(NAME, [[(pa, 0)], [(pb, 0), (pc, GAP), (pd, GAP)], [(pe, 0)]], gaps=[0.10, 0.10])
    st.write_numbers(NAME, {"d": {"worst_two": [int(k) + 1 for k in sens["worst"]],
                                  "work_exact_adjoint_forward": [float(w) for w in sens["work"]]},
                            "b": {"angles_deg": [float(a % 180) for a in ang]},
                            "c": {"work": [float(w) for w in W], "cvar50": float(W[worst_mask(W)].mean())}})


if __name__ == "__main__":
    main()
