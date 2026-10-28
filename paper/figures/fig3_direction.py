#!/usr/bin/env python3
"""Fig. 3, direction dependence of the simulated cells: (a) 12-direction roses of specific Young's modulus, peak
stress, work and SENT toughness K_Q, (b) the direction dependence D of stiffness, strength and work in 3D, (c) the
weakest of 12 directions with bootstrap 95 % ellipses, (d) D of the four properties.

Data:
  data/directional/rose_rows.csv, rose_statistics.json        roses: 12 directions x 16 realizations
  data/directional/direction_dependence.json                   D and 95 % intervals of work and peak stress; D of the
                                                               homogenized Young's modulus with its mesh range
  data/directional/direction_dependence_with_stiffness.json    the Young's-modulus roses (homogenized elastic cell)
  data/directional/direction_dependence_crax_mwomega.json,
  data/directional/direction_dependence_crax_wu_lv.json        the same quantities for CRAX-MWΩ and CRAX-WU-LV
  data/cracked_specimens/kq_rose_statistics.json,
  data/cracked_specimens/kq_rose_crax_mwomega.json             K_Q roses of the virtual SENT specimens
  designs/<key>/design.npy                                     cell thumbnails

The 3D drawing (`draw_3d`) and the data accessors are shared with Fig. 4 (printed roses) and SI Fig. S6.
Output: out/fig3_direction.pdf / .png; numbers in out/fig3_direction_numbers.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy import stats

import datasets as ds
import style as st

NAME = "fig3_direction"
TEXT, MUTE, RULE, SOFT, PAPER = st.TEXT, st.MUTE, st.RULE, st.SOFT, st.PAPER
DESIGN = st.DESIGN
FS_BODY, FS_SMALL, FS_TITLE = st.BODY, st.SMALL, st.TITLE
FULL_W = st.FULL_W
MS = 5.0
ANCHOR = "crax_womega"
ANG = np.array(ds.ROSE_ANGLES, float)
T975 = float(stats.t.ppf(0.975, 15))
PHI = "$\\phi$"
W12 = np.full(12, 1 / 12)
NUM = {}


def pick(d, k):
    """d[k] for a design key k (a KeyError names the missing design)"""
    if k not in d:
        raise KeyError(k)
    return d[k]


def has(d, k):
    return k in d


DIR = st.DATA / "directional"
J = ds.rose_statistics()
assert J["missing"] == {}, J["missing"]
DD = ds.read_json(DIR / "direction_dependence.json")
STIFF = ds.read_json(DIR / "direction_dependence_with_stiffness.json")["stiffness"]["designs"]
KQ = ds.read_json(st.DATA / "cracked_specimens" / "kq_rose_statistics.json")
assert KQ["meta"]["claim18_all_reproduced"]
EXTRA = {"crax_mwomega": ds.read_json(DIR / "direction_dependence_crax_mwomega.json"),
         "crax_wu_lv": ds.read_json(DIR / "direction_dependence_crax_wu_lv.json")}
M3WKQ = ds.read_json(st.DATA / "cracked_specimens" / "kq_rose_crax_mwomega.json")["design"]
PDD = ds.read_json(st.PRINTED / "direction_dependence.json")         # printed roses (experiments/printed)


def dlog(x):
    """D of a deterministic profile: weighted SD of the log values over the 12 directions"""
    lx = np.log(x)
    return float(np.sqrt((W12 * (lx - (W12 * lx).sum()) ** 2).sum()))


def d_sim(k, q):
    """simulated D of design k for q in E | peak | work | KQ -> (D, lo, hi, interval kind)"""
    if k in EXTRA:
        X = EXTRA[k]
        if q == "KQ":
            d = M3WKQ if k == "crax_mwomega" else pick(KQ["sent"]["designs"], k)
            return float(d["D"]), float(d["D_ci95"][0]), float(d["D_ci95"][1]), "95 % CI"
        if q == "E":
            s = X["stiffness"]
            return float(s["D_E"]), float(s["D_E_range_x1_x3"][0]), float(s["D_E_range_x1_x3"][1]), "mesh range x1-x3"
        d = X["designs"][q]
        return float(d["D"]), float(d["D_ci95"][0]), float(d["D_ci95"][1]), "95 % CI"
    if q == "E":
        s = pick(DD["stiffness"]["designs"], k)
        return float(s["D_E"]), float(s["D_E_range_x1_x3"][0]), float(s["D_E_range_x1_x3"][1]), "mesh range x1-x3"
    if q == "KQ":
        d = pick(KQ["sent"]["designs"], k)
        return float(d["D"]), float(d["D_ci95"][0]), float(d["D_ci95"][1]), "95 % CI"
    d = pick(DD["designs"][q], k)
    return float(d["D"]), float(d["D_ci95"][0]), float(d["D_ci95"][1]), "95 % CI"


PDKEY = ("crax_womega", "squashed_honeycomb", "regular_hexagon")    # printed over their full roses
PD_SEC = {"E": ("spec_k", "primary_roses_day_adjusted"), "peak": ("spec_sigma", "primary_day_adjusted"),
          "work": ("spec_W", "primary_day_adjusted")}


def d_print(k, q):
    """printed D of design k for q in E | peak | work -> (D, lo, hi), day-adjusted primary analyses"""
    x = pick(PDD["analyses"][PD_SEC[q][0]][PD_SEC[q][1]], k)
    return float(x["D"]), float(x["ci95"][0]), float(x["ci95"][1])


def load(k):
    """roses of design k: specific work and peak stress per direction (mean, 95 % t half-width), Young's modulus"""
    if k == "crax_mwomega":
        X = EXTRA[k]
        vol = float(X["stiffness"]["binary_volume_used_for_specific"])
        W, Pk = ds.rose(k, divisor=vol)
        Ps = Pk / vol
        rs = X["designs"]["rose_specific"]
        assert np.allclose(W.mean(1), rs["work_angle_means"], rtol=1e-8)
        assert np.allclose(Ps.mean(1), rs["peak_angle_means"], rtol=1e-8)
        m, pm = W.mean(1), Ps.mean(1)
        jd = dict(swing=float(m.max() / m.min()), peak_swing=float(pm.max() / pm.min()))
        E = np.array(X["stiffness"]["specific_E_young_12"], float)
        assert abs(dlog(E) - X["stiffness"]["D_E"]) < 1e-9
    else:
        W, Pk = ds.rose(k)
        Ps = Pk / st.specific_divisor(k)
        jd = J["designs"][k]
        m, pm = W.mean(axis=1), Ps.mean(axis=1)
        assert np.allclose(m, jd["angle_means"], rtol=0, atol=1e-15), k
        assert abs(W.mean() - jd["mean"]) < 1e-15 and abs(m.min() - jd["worst"]) < 1e-15, k
        assert ds.ROSE_ANGLES[int(m.argmin())] == jd["worst_deg"], k
        if jd["swing"] is not None:
            assert abs(m.max() / m.min() - jd["swing"]) < 1e-12, k
        if jd["peak_swing"] is not None:
            assert abs(pm.max() / pm.min() - jd["peak_swing"]) < 1e-12, k
        E = None
        if k in EXTRA:
            E = np.array(EXTRA[k]["stiffness"]["specific_E_young_12"], float)
            assert abs(dlog(E) - EXTRA[k]["stiffness"]["D_E"]) < 1e-9
            rs = EXTRA[k]["designs"]["rose_specific"]
            assert np.allclose(m, rs["work_angle_means"], rtol=1e-8) and np.allclose(pm, rs["peak_angle_means"],
                                                                                   rtol=1e-8)
        if has(STIFF, k):
            E = np.array(pick(STIFF, k)["specific_E_young_12"], float)
            assert abs(dlog(E) - pick(DD["stiffness"]["designs"], k)["D_E"]) < 1e-6, k
    n = W.shape[1]
    half = lambda X: T975 * X.std(axis=1, ddof=1) / np.sqrt(n)
    out = dict(W=W, Ps=Ps, J=jd, n=n, w_mean=m, w_half=half(W), p_mean=pm, p_half=half(Ps))
    if E is not None:
        out["E"] = E
    return out


def thumbnail_cell(k):
    """cell thumbnail: the evaluated cell (st.design_cell: support-rule binary; CRAX-MWΩ the 0.5 level set of its
    physical density, as in Fig. 2c); hexagon: centred L x L window"""
    r = st.design_cell(k) > 0.5
    if r.shape[0] != r.shape[1]:
        r0 = (r.shape[0] - r.shape[1]) // 2
        r = r[r0:r0 + r.shape[1], :]
    return r


def thumb(B, k, x, y, s):
    ta = B.ax(x, y, s, s)
    ta.imshow(**st.hi(ta, thumbnail_cell(k)), cmap=DESIGN, origin="lower", vmin=0, vmax=1)
    st.tile_axes(ta, lw=0.6)
    return ta


def kq_rose(k):
    """K_Q rose of a design, sorted by the load direction phi"""
    d = M3WKQ if k == "crax_mwomega" else pick(KQ["sent"]["designs"], k)
    phi = np.array(d["phi"], float)
    o = np.argsort(phi)
    y = np.array(d["angle_means"], float)[o]
    h = np.array(d["angle_ci95_halfwidth_t3"], float)[o]
    filled = np.ones(len(y), bool)
    if "c4_completion" in d:                       # SIMP-KΩ: phi 90 (label 0) completed by four-fold symmetry
        filled = np.array([not (L == 0) for L in np.array(d["labels"])[o]])
    assert np.allclose(phi[o], ANG), k
    return dict(y=y, h=h, filled=filled, swing=float(d["swing"]), D=float(d["D"]), n=4)


def legend_texts_black(lg):
    for t in lg.get_texts():
        t.set_color(TEXT)


# ====================================================================================================== panel a
A_KEYS = ["crax_womega", "crax_mwomega", "squashed_honeycomb", "regular_hexagon", "running_bond", "simp_komega",
          "crax_wu", "crax_wu_lv"]
A_ROWS = [("E", 0.38), ("peak", 0.32), ("work", 0.54), ("KQ", 0.38)]


def panel_a(D):
    nc = len(A_KEYS)
    xl, xr, gp = 0.64, 0.06, 0.13
    wp = (FULL_W - xl - xr - (nc - 1) * gp) / nc
    leg_h, th, hd = 0.21, 0.21, 0.08
    stat, rgap, xlab = 0.145, 0.07, 0.38
    H = leg_h + th + hd + sum(stat + h for _, h in A_ROWS) + rgap * (len(A_ROWS) - 1) + xlab
    fig = plt.figure(figsize=(FULL_W, H))
    B = st.Box(fig)
    xs = np.r_[ANG, 180.0]
    KR = {k: kq_rose(k) for k in A_KEYS}
    pmax = max(float((D[k]["p_mean"] + D[k]["p_half"]).max()) for k in A_KEYS)
    wmax = max(float((D[k]["w_mean"] + D[k]["w_half"]).max()) for k in A_KEYS)
    emax = max(float(D[k]["E"].max()) for k in A_KEYS)
    qmax = max(float((KR[k]["y"] + KR[k]["h"]).max()) for k in KR)
    assert wmax * 1e3 < 1.08 and pmax < 0.205 and emax < 182 and qmax < 0.33, (wmax, pmax, emax, qmax)
    spec = {"E": dict(yl=(0, 190), ticks=[0, 50, 100, 150], show=[0, 100], lab="specific\nYoung's\nmodulus"),
            "peak": dict(yl=(0, 0.21), ticks=[0, 0.1, 0.2], show=[0, 0.1, 0.2], lab="specific\npeak\nstress"),
            "work": dict(yl=(0, 1.12), ticks=[0, 0.5, 1.0], show=[0, 0.5, 1.0], lab="specific\nwork\n(×10$^{-3}$)"),
            "KQ": dict(yl=(0, 0.33), ticks=[0, 0.1, 0.2, 0.3], show=[0, 0.2], lab="specific\n$K_Q$\n(SENT)")}

    def series(k, q):
        d = D[k]
        if q == "E":
            v = d["E"]
            return v, None, float(v.max() / v.min()), d_sim(k, "E")[0]
        if q == "peak":
            return d["p_mean"], d["p_half"], d["J"]["peak_swing"], d_sim(k, "peak")[0]
        if q == "work":
            return d["w_mean"] * 1e3, d["w_half"] * 1e3, d["J"]["swing"], d_sim(k, "work")[0]
        r = KR[k]
        assert abs(r["D"] - d_sim(k, "KQ")[0]) < 1e-12
        return r["y"], r["h"], r["swing"], r["D"]

    num = {}
    ytop_th = H - leg_h
    rend = fig.canvas.get_renderer()
    for j, k in enumerate(A_KEYS):
        x0 = xl + j * (wp + gp)
        thumb(B, k, x0, ytop_th - th, th)
        nm = st.label(k).replace(" ", "\n")
        t_ = B.text(x0 + th + 0.03, ytop_th - th / 2, nm, fontsize=FS_SMALL + 0.5, va="center", ha="left",
                    linespacing=1.0, color=st.color(k), fontweight="bold" if k == ANCHOR else "normal")
        if x0 + th + 0.03 + t_.get_window_extent(rend).width / fig.dpi > x0 + wp + gp - 0.03:   # break at hyphen
            t_.set_text(nm.split("-", 1)[0] + "-\n" + nm.split("-", 1)[1])
        num[k] = {}
        y = ytop_th - th - hd
        for r, (q, h) in enumerate(A_ROWS):
            y -= stat
            yax = y - h
            sp = spec[q]
            yv, hv, sw, dval = series(k, q)
            amv = series(ANCHOR, q)[0]
            ax = B.ax(x0, yax, wp, h)
            y2 = np.r_[yv, yv[0]]
            if k != ANCHOR:
                ax.plot(xs, np.r_[amv, amv[0]], color=st.color(ANCHOR), lw=0.8, ls=(0, (2.6, 1.6)), alpha=0.85,
                        zorder=2)
            if hv is not None:
                h2 = np.r_[hv, hv[0]]
                ax.fill_between(xs, y2 - h2, y2 + h2, color=st.color(k), alpha=0.22, lw=0, zorder=1)
            ax.plot(xs, y2, color=st.color(k), lw=1.2, zorder=3)
            filled = KR[k]["filled"] if q == "KQ" else np.ones(12, bool)
            ax.scatter(ANG[filled], yv[filled], s=8, color=st.color(k), edgecolor="white", lw=0.35, zorder=4)
            if (~filled).any():
                ax.scatter(ANG[~filled], yv[~filled], s=12, facecolor="white", edgecolor=st.color(k), lw=0.8,
                           zorder=5)
            if q == "work":
                iw = int(np.argmin(yv))
                ax.scatter(ANG[iw], yv[iw], s=26, marker="D", facecolor="white", edgecolor=st.color(k), lw=0.9,
                           zorder=5)
            ax.set_xlim(-8, 188)
            ax.set_ylim(*sp["yl"])
            ax.xaxis.set_major_locator(FixedLocator([0, 30, 60, 90, 120, 150, 180]))
            ax.set_xticklabels(["0", "", "60", "", "120", "", "180"] if r == len(A_ROWS) - 1 else [])
            ax.yaxis.set_major_locator(FixedLocator(sp["ticks"]))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda v, _, sh=tuple(sp["show"]): f"{v:g}" if any(abs(v - u) < 1e-9 for u in sh) else ""))
            ax.tick_params(length=2.2, pad=1.5)
            if j == 0:
                ax.set_ylabel(sp["lab"], labelpad=3, linespacing=1.0, fontsize=FS_BODY)
            else:
                ax.set_yticklabels([])
            B.text(x0, yax + h + 0.03, f"×{sw:.2f} · $D$ {dval:.2f}", fontsize=FS_SMALL, color=TEXT, va="bottom")
            num[k][q] = dict(values=[float(v) for v in yv], max_over_min=float(sw), D=dval)
            y = yax - rgap
        num[k]["worst_direction_work"] = dict(deg=int(ANG[int(np.argmin(D[k]["w_mean"]))]),
                                              work_x1e3=float(D[k]["w_mean"].min() * 1e3))
    y_bot_ax = y + rgap
    B.text(xl + (FULL_W - xl - xr) / 2, y_bot_ax - 0.19, f"load direction {PHI} (°), measured from the cell x axis",
           fontsize=FS_BODY, color=TEXT, ha="center", va="top")
    hs = [Line2D([], [], color=SOFT, lw=1.2, marker="o", ms=2.8, mfc=SOFT, mec="white", mew=0.35),
          plt.Rectangle((0, 0), 1, 1, fc=MUTE, alpha=0.3, lw=0),
          Line2D([], [], color=st.color(ANCHOR), lw=0.8, ls=(0, (2.6, 1.6))),
          Line2D([], [], ls="", marker="D", ms=4.4, mfc="white", mec=SOFT, mew=0.9),
          Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=SOFT, mew=0.8)]
    lg = fig.legend(hs, ["direction mean", "95 % CI", "CRAX-WΩ, for comparison", "worst direction (work)",
                         "by symmetry"],
                    loc="upper right", bbox_to_anchor=((FULL_W - 0.02) / B.W, (H + 0.015) / B.H), ncol=5,
                    frameon=False, fontsize=FS_BODY, handlelength=1.6, handletextpad=0.4, columnspacing=1.1,
                    borderpad=0.1)
    legend_texts_black(lg)
    B.letter("a")
    NUM["a"] = num
    st.check_bounds(fig, "a")
    return st.save_panel(fig, NAME, "a")


# ====================================================================================================== panel b (3D)
D_KEYS = ["crax_womega", "crax_mwomega", "squashed_honeycomb", "regular_hexagon", "running_bond", "voronoi_foam",
          "simp_komega", "crax_wu", "crax_wu_lv"]
D_Q = [("E", "Young's\nmodulus"), ("peak", "peak\nstress"), ("work", "work"), ("KQ", "$K_Q$\n(SENT)")]
H2 = 3.40                                      # row 2 height (3D plot | weakest scatter), in
W3D = 4.53                                     # width of the 3D panel
HD = 1.85                                      # row 3 height (dot plot)
R3D = (0.60, 0.29, 0.30, 0.04)                 # 3D axes margins: left, bottom, right, top
ZOOM3D = 1.04
VIEW = dict(elev=24, azim=-48)
LIM3 = dict(x=(0, 1.0), y=(0, 0.65), z=(0, 0.60))
TICK3 = dict(x=[0, 0.2, 0.4, 0.6, 0.8, 1.0], y=[0, 0.2, 0.4, 0.6], z=[0, 0.2, 0.4, 0.6])
LIM3_PRINTED = dict(x=(0, 0.3), y=(0, 0.3), z=(0, 0.6))
CAP3 = 0.009                                   # half-length of the printed CI end caps (units of D)
TICK3_PRINTED = dict(x=[0, 0.1, 0.2, 0.3], y=[0.1, 0.2, 0.3], z=[0, 0.2, 0.4, 0.6])
CUBE = 0.03                                    # side of the origin marker cube (D units)
LBL3 = {"crax_wu_lv": (-9, 4, "right", False), "crax_mwomega": (9, 4, "left", False),
        "crax_womega": (18, -10, "left", True), "squashed_honeycomb": (-4, 25, "center", True),
        "regular_hexagon": (-12, -3, "right", True), "running_bond": (-4, -15, "right", True),
        "voronoi_foam": (10, 18, "left", True), "simp_komega": (9, 4, "left", False),
        "crax_wu": (-9, 3, "right", False)}
LBL3_PRINTED = {"crax_womega": (14, 12, "left", True), "squashed_honeycomb": (-20, 22, "right", True),
                "regular_hexagon": (-8, 10, "right", True)}
SIM_REGIME, PRINT_REGIME = "$\\ell_{ch}/L$ = 1.64", "$\\ell_{ch}/L$ ≈ 0.04"


def draw_3d(fig, rect, mode, zoom=0.94, iso_off=(-10, -14), iso_txt="isotropic in\nall three ($D$ = 0)", lims=None,
            ticks=None, cube=None, zpad=1, iso_va="top"):
    """3D direction-dependence plot: mode "sim" (every design, simulated) or "printed" (the three printed roses,
    open markers, with the simulated positions as small translucent references joined by dotted lines)"""
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_axes(rect, projection="3d")
    ax.set_proj_type("ortho")
    lims = lims or LIM3                                               # equal scale per unit D on all three axes
    ticks = ticks or TICK3
    ax.set_xlim(*lims["x"])
    ax.set_ylim(*lims["y"])
    ax.set_zlim(*lims["z"])
    ax.set_box_aspect(tuple(v[1] - v[0] for v in lims.values()), zoom=zoom)
    ax.view_init(**VIEW)
    ax.set_xticks(ticks["x"])
    ax.set_yticks(ticks["y"])
    ax.set_zticks(ticks["z"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor(RULE)
        axis._axinfo["grid"].update(color=RULE, linewidth=0.5)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.25)
        axis.line.set_color(MUTE)
        axis.line.set_linewidth(0.7)
    ax.tick_params(axis="both", labelsize=FS_BODY, pad=0, colors=TEXT)
    if mode == "sim":
        ax.set_xlabel("$D$, specific stiffness", fontsize=FS_BODY, labelpad=3)
        ax.set_ylabel("$D$, specific strength", fontsize=FS_BODY, labelpad=3)
    else:
        ax.set_xlabel("$D$, specific\nelastic modulus", fontsize=FS_BODY, labelpad=6, linespacing=1.0)
        ax.set_ylabel("$D$, specific\nstrength", fontsize=FS_BODY, labelpad=6, linespacing=1.0)
    ax.set_zlabel("$D$, specific work", fontsize=FS_BODY, labelpad=zpad)
    c = cube or CUBE
    V = np.array([[0, 0, 0], [c, 0, 0], [c, c, 0], [0, c, 0], [0, 0, c], [c, 0, c], [c, c, c], [0, c, c]])
    faces = [[V[i] for i in f] for f in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
                                         [3, 0, 4, 7])]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=(0.55, 0.56, 0.6, 0.35), edgecolor=MUTE, lw=0.4))
    pts, rec = {}, {}
    keys = D_KEYS if mode == "sim" else [k for k in D_KEYS if k in PDKEY]
    for k in keys:
        col = st.color(k)
        mk = "o"
        sz = (MS * 1.25) ** 2
        (x, xl_, xh), (y, yl_, yh), (z, zl_, zh) = [d_sim(k, q)[:3] for q in ("E", "peak", "work")]
        if mode == "sim":
            ax.plot([x, x], [y, y], [0, z], color=col, lw=0.6, alpha=0.75)                   # drop line
            ax.scatter([x], [y], [0], marker=mk, s=16, color=col, alpha=0.45, lw=0, depthshade=False)  # shadow
            ax.plot([x, x], [yl_, yh], [z, z], color=col, lw=1.4, solid_capstyle="butt")    # 95 % CI, strength
            ax.plot([x, x], [y, y], [zl_, zh], color=col, lw=1.4, solid_capstyle="butt")    # 95 % CI, work
            if xh - xl_ > 0.004:                                                              # mesh range, stiffness
                ax.plot([xl_, xh], [y, y], [z, z], color=MUTE, lw=1.0, solid_capstyle="butt")
            ax.scatter([x], [y], [z], marker=mk, s=sz, color=col, edgecolor="white", lw=0.6, depthshade=False)
            pts[k] = (x, y, z)
            rec[st.label(k)] = dict(E=x, peak=y, work=z)
            continue
        (px, pxl, pxh), (py, pyl, pyh), (pz, pzl, pzh) = [d_print(k, q) for q in ("E", "peak", "work")]
        ax.plot([x, px], [y, py], [z, pz], color=col, lw=0.7, ls=(0, (1.2, 1.6)), alpha=0.9)   # simulated reference
        ax.scatter([x], [y], [z], marker=mk, s=sz * 0.45, color=col, alpha=0.45, lw=0, depthshade=False)
        if pz > 0.005:
            ax.plot([px, px], [py, py], [0, pz], color=col, lw=0.6, alpha=0.75)
        ax.scatter([px], [py], [0], marker=mk, s=16, facecolor="none", edgecolor=col, lw=0.6, alpha=0.75,
                   depthshade=False)
        for seg in (([pxl, pxh], [py, py], [pz, pz]), ([px, px], [pyl, pyh], [pz, pz]),
                    ([px, px], [py, py], [pzl, pzh])):
            ax.plot(*seg, color=col, lw=1.2, solid_capstyle="butt")                          # printed 95 % CIs
        hx, hy = CAP3 * np.sin(np.radians(-VIEW["azim"])), CAP3 * np.cos(np.radians(-VIEW["azim"]))
        for cx, cy, cz in ((pxl, py, pz), (pxh, py, pz), (px, pyl, pz), (px, pyh, pz)):
            ax.plot([cx, cx], [cy, cy], [cz - CAP3, cz + CAP3], color=col, lw=1.0, solid_capstyle="butt")
        for cz in (pzl, pzh):
            ax.plot([px - hx, px + hx], [py - hy, py + hy], [cz, cz], color=col, lw=1.0, solid_capstyle="butt")
        ax.scatter([px], [py], [pz], marker=mk, s=sz, facecolor="white", edgecolor=col, lw=1.2, depthshade=False)
        pts[k] = (px, py, pz)
        rec[st.label(k)] = dict(printed=dict(E=[px, pxl, pxh], peak=[py, pyl, pyh], work=[pz, pzl, pzh]),
                                simulated=dict(E=x, peak=y, work=z))
    fig.canvas.draw()                                                 # fixes the projection before placing labels
    PJ = ax.get_proj()
    offs = LBL3 if mode == "sim" else LBL3_PRINTED
    for k in keys:
        x2, y2, _ = proj3d.proj_transform(*pts[k], PJ)
        dx, dy, ha, lead = offs[k]
        ax.annotate(st.label(k), xy=(x2, y2), xytext=(dx, dy), textcoords="offset points", fontsize=FS_BODY, ha=ha,
                    va="center", color=st.color(k), fontweight="bold" if k == ANCHOR else "normal",
                    annotation_clip=False, zorder=10,
                    arrowprops=dict(arrowstyle="-", color=st.color(k), lw=0.5, shrinkA=0, shrinkB=3) if lead else None)
    x2, y2, _ = proj3d.proj_transform(0, 0, 0, PJ)
    ax.annotate(iso_txt, xy=(x2, y2), xytext=iso_off, textcoords="offset points", fontsize=FS_BODY, ha="right",
                va=iso_va, color=TEXT, annotation_clip=False, linespacing=1.0,
                arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.5, shrinkA=1, shrinkB=1))
    return ax, rec


def panel_3d(Wp, Hp):
    fig = plt.figure(figsize=(Wp, Hp))
    B = st.Box(fig)
    num = {}
    for k in D_KEYS:
        for q, _ in D_Q:
            v, lo, hi, kind = d_sim(k, q)
            num.setdefault(st.label(k), {})[q] = dict(D=v, lo=lo, hi=hi, interval=kind)
    draw_3d(fig, [R3D[0] / Wp, R3D[1] / Hp, (Wp - R3D[0] - R3D[2]) / Wp, (Hp - R3D[1] - R3D[3]) / Hp], "sim",
            zoom=ZOOM3D, zpad=-3)
    yl0 = Hp - 0.10
    B.vline(0.30, yl0 - 0.06, yl0 + 0.06, color=SOFT, lw=1.4)
    B.marker(0.30, yl0, marker="o", ms=5.0, mfc=SOFT, mec="white", mew=0.5)
    B.text(0.40, yl0, f"simulated ({SIM_REGIME}), 95 % CI", fontsize=FS_BODY, color=TEXT, va="center")
    t_ = B.text(0.40, yl0 - 0.17, st.label("crax_mwomega"), fontsize=FS_BODY, color=st.color("crax_mwomega"),
                va="center")
    fig.canvas.draw()
    B.text(0.40 + t_.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi, yl0 - 0.17,
           ": optimized at $\\ell_{ch}/L$ = 0.10", fontsize=FS_BODY, color=TEXT, va="center")
    B.letter("b")
    NUM["b_3d"] = num
    st.check_bounds(fig, "b")
    return st.save_panel(fig, NAME, "b")


# ====================================================================================================== panel c
WEAK = ["simp_ku_lv", "crax_womega", "crax_mwomega", "crax_wu", "crax_wu_lv", "simp_ku", "simp_komega",
        "running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam"]
CHI2_95 = float(stats.chi2.ppf(0.95, 2))
BOOT_E, SEED_E = 10000, 20261020


def weakest_boot(W, Ps, rng):
    """bootstrap of (weakest-direction work, weakest-direction peak): realizations resampled jointly across the 12
    directions, weakest direction re-selected in every resample (separately for work and peak)"""
    n = W.shape[1]
    idx = rng.integers(0, n, size=(BOOT_E, n))
    return W[:, idx].mean(axis=2).min(axis=0), Ps[:, idx].mean(axis=2).min(axis=0)


def ellipse_xy(c, cov, npts=120):
    t = np.linspace(0, 2 * np.pi, npts)
    ev, V = np.linalg.eigh(cov)
    ev = np.clip(ev, 0, None)
    circ = np.stack([np.cos(t), np.sin(t)])
    pts = V @ (np.sqrt(CHI2_95 * ev)[:, None] * circ)
    return c[0] + pts[0], c[1] + pts[1]


def panel_weakest(D, Wp, Hp):
    fig = plt.figure(figsize=(Wp, Hp))
    B = st.Box(fig)
    rng = np.random.default_rng(SEED_E)
    xs0 = 0.62
    ws = Wp - xs0 - 0.05
    ya0, ya1 = 0.42, Hp - 0.46
    a = B.ax(xs0, ya0, ws, ya1 - ya0)
    B.text(0.20, Hp - 0.01, "weakest of 12 directions", fontsize=FS_TITLE, color=TEXT, ha="left", va="top")
    B.text(0.20, Hp - 0.17, "95 % confidence ellipses", fontsize=FS_BODY, color=TEXT, ha="left", va="top")
    a.set_xlabel("specific work (×10$^{-3}$)", labelpad=2, fontsize=FS_BODY)
    a.set_ylabel("specific peak stress", labelpad=3, fontsize=FS_BODY)
    a.grid(True, color=RULE, lw=0.5, zorder=0)
    a.set_axisbelow(True)
    ell = {}
    for k in WEAK:
        d = D[k]
        wm, pm = d["W"].mean(axis=1), d["Ps"].mean(axis=1)
        ww, wpk = float(wm.min()), float(pm.min())
        bw, bp = weakest_boot(d["W"], d["Ps"], rng)
        X = np.stack([bw * 1e3, bp])
        cov = np.cov(X)
        ex, ey = ellipse_xy((ww * 1e3, wpk), cov)
        a.fill(ex, ey, color=st.color(k), alpha=0.18, lw=0, zorder=2)
        a.plot(ex, ey, color=st.color(k), lw=0.7, zorder=3, alpha=0.9)
        a.plot([ww * 1e3], [wpk], "o", ms=MS, color=st.color(k), mec="white", mew=0.5, zorder=5, clip_on=False)
        ell[st.label(k)] = dict(weakest_work_x1e3=ww * 1e3, weakest_work_deg=int(ANG[int(wm.argmin())]),
                                weakest_peak=wpk, weakest_peak_deg=int(ANG[int(pm.argmin())]),
                                ellipse_x_range=[float(ex.min()), float(ex.max())],
                                ellipse_y_range=[float(ey.min()), float(ey.max())])
    ymax = max(e["ellipse_y_range"][1] for e in ell.values())
    a.set_xlim(-0.03, 1.06)
    a.set_ylim(-0.006, max(0.136, ymax + 0.006))
    xl_, yl_ = a.get_xlim(), a.get_ylim()
    upx, upy = (xl_[1] - xl_[0]) / (ws * 72), (yl_[1] - yl_[0]) / ((ya1 - ya0) * 72)
    side = {"crax_womega": "right", "squashed_honeycomb": "above", "simp_komega": "below", "regular_hexagon": "left",
            "running_bond": "below", "voronoi_foam": "right", "crax_wu": "below", "crax_wu_lv": "right",
            "crax_mwomega": "right"}
    lines2 = {"regular_hexagon": "regular\nhexagon"}
    for k, sd_ in side.items():
        e = ell[st.label(k)]
        cx, cy = e["weakest_work_x1e3"], e["weakest_peak"]
        (x0e, x1e), (y0e, y1e) = e["ellipse_x_range"], e["ellipse_y_range"]
        g = 2.5
        pos = {"right": (x1e + g * upx, cy, "left", "center"), "left": (x0e - g * upx, cy, "right", "center"),
               "above": (cx, y1e + g * upy, "center", "bottom"), "below": (cx, y0e - g * upy, "center", "top")}[sd_]
        a.text(pos[0], pos[1], lines2.get(k, st.label(k)), ha=pos[2], va=pos[3], fontsize=FS_SMALL + 0.5,
               color=st.color(k), linespacing=1.0, fontweight="bold" if k == ANCHOR else "normal", zorder=6)
    a.annotate("SIMP-KU, SIMP-KU-LV\n(both ≈ 0)", (0, 0), textcoords="offset points", xytext=(6, 5), ha="left",
               va="bottom", fontsize=FS_SMALL + 0.5, color=st.color("simp_ku"), linespacing=1.0)
    a.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_major_locator(FixedLocator([0, 0.04, 0.08, 0.12]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.tick_params(length=2.2, pad=1.5)
    NUM["c_weakest"] = ell
    B.letter("c")
    st.check_bounds(fig, "c")
    return st.save_panel(fig, NAME, "c")


# ====================================================================================================== panel d
D_QL = [("E", "Young's modulus"), ("peak", "peak stress"), ("work", "work"), ("KQ", "$K_Q$, virtual SENT")]


def panel_dots(Hp):
    fig = plt.figure(figsize=(FULL_W, Hp))
    B = st.Box(fig)
    xa0, xa1 = 0.62, FULL_W - 0.03
    ya0, ya1 = 0.30, Hp - 0.05
    a = B.ax(xa0, ya0, xa1 - xa0, ya1 - ya0)
    YL = (-0.09, 1.04)
    a.set_xlim(-0.5, len(D_QL) - 0.5)
    a.set_ylim(*YL)
    for g in range(len(D_QL)):
        if g % 2 == 1:
            a.axvspan(g - 0.5, g + 0.5, color=PAPER, lw=0, zorder=0)
    for v in (0.2, 0.4, 0.6, 0.8, 1.0):
        a.axhline(v, color=RULE, lw=0.5, zorder=0.5)
    a.axhline(0, color=SOFT, lw=1.1, zorder=1)
    a.text(len(D_QL) - 0.52, -0.012, "$D$ = 0: isotropic", fontsize=FS_BODY, color=TEXT, ha="right", va="top",
           zorder=6)
    a.set_xticks(range(len(D_QL)))
    a.set_xticklabels([lab for _, lab in D_QL], fontsize=FS_TITLE, color=TEXT)
    a.tick_params(axis="x", length=0, pad=3)
    a.yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.tick_params(axis="y", length=2.2, pad=1.5)
    a.set_ylabel("direction\ndependence $D$", fontsize=FS_BODY, labelpad=3, linespacing=1.0)
    a.spines["bottom"].set_visible(False)
    nk = len(D_KEYS)
    offs = (np.arange(nk) - (nk - 1) / 2) * 0.095
    for g, (q, _lab) in enumerate(D_QL):
        dwo = d_sim(ANCHOR, q)[0]
        a.plot([g - 0.47, g + 0.47], [dwo, dwo], color=st.color(ANCHOR), lw=0.8, ls=(0, (1.2, 1.4)), zorder=2)
        for i, k in enumerate(D_KEYS):
            v, lo, hi, kind = d_sim(k, q)
            x = g + offs[i]
            if q == "E":
                a.plot([x, x], [lo, hi], color=MUTE, lw=0.9, zorder=3, solid_capstyle="butt")
            else:
                a.plot([x, x], [lo, hi], color=st.color(k), lw=1.3, zorder=3, solid_capstyle="butt")
                for yv in (lo, hi):
                    a.plot([x - 0.022, x + 0.022], [yv, yv], color=st.color(k), lw=0.9, zorder=3)
            a.plot([x], [v], "o", ms=MS, color=st.color(k), mec="white", mew=0.5, zorder=5)
    rend = fig.canvas.get_renderer()
    upi = len(D_QL) / (xa1 - xa0)
    dpu = (YL[1] - YL[0]) / (ya1 - ya0)
    rows = [D_KEYS[:3], D_KEYS[3:6], D_KEYS[6:]]
    a.plot([-0.47, -0.35], [0.665, 0.665], color=st.color(ANCHOR), lw=0.8, ls=(0, (1.2, 1.4)), zorder=6)
    a.text(-0.31, 0.665, "CRAX-WΩ level", fontsize=FS_BODY, color=TEXT, va="center", zorder=6)
    for r, keys in enumerate(rows):
        x, yk = 0.58, 0.965 - r * 0.125
        for k in keys:
            a.plot([x, x], [yk - 0.05 * dpu, yk + 0.05 * dpu], color=st.color(k), lw=1.2, zorder=6)
            a.plot([x], [yk], "o", ms=MS, color=st.color(k), mec="white", mew=0.5, zorder=7)
            t = a.text(x + 0.06, yk, st.label(k), fontsize=FS_BODY, color=st.color(k), va="center", zorder=7,
                       fontweight="bold" if k == ANCHOR else "normal")
            x += 0.06 + t.get_window_extent(rend).width / fig.dpi * upi + 0.16
    B.letter("d")
    st.check_bounds(fig, "d")
    return st.save_panel(fig, NAME, "d")


def direction_data():
    return {k: load(k) for k in sorted(set(A_KEYS) | set(WEAK))}


def main():
    st.apply()
    D = direction_data()
    pa = panel_a(D)
    pb = panel_3d(W3D, H2)
    pc = panel_weakest(D, FULL_W - W3D, H2)
    pd = panel_dots(HD)
    st.stack(NAME, [[(pa, 0)], [(pb, 0), (pc, 0)], [(pd, 0)]], gaps=[0.07, 0.07])
    st.write_numbers(NAME, NUM)


if __name__ == "__main__":
    main()
