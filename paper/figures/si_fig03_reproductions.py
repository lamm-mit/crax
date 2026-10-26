#!/usr/bin/env python3
"""SI Fig. S3, solver verification and the V-notch twins:
  top     (si_fig03_wu_nguyen)  Wu and Nguyen (2018) reproductions, plane stress: SENT tension under five evaluation
          protocols, SENT shear and notched three-point bending against the reference curves digitized from their
          Figs. 11, 13 and 16, with the final damage
  bottom  (si_fig03_vnotch_twins)  V-notch three-point bending: load curves of the SIMP and CRAX twins (deterministic
          field and four realizations) and the two twins with their final damage

Data: data/verification/wu_nguyen_2018/ (curves, summaries, final damage, protocol convergence, digitized
references); data/standard_problems/curves.csv, twin_rows.csv and fields/ (the twin selection of Fig. 2).
Output: out/si_fig03_wu_nguyen.pdf / .png and out/si_fig03_vnotch_twins.pdf / .png.
"""
import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from cmcrameri import cm as ccm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import datasets as ds
import fig2_certification as F2
import style as st

SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
WU_DIR = st.DATA / "verification" / "wu_nguyen_2018"
BOARD_INK = "#0b1626"                              # reference markers (dark ink)
NUM = {}

# ------------------------------------------------------------------ Wu & Nguyen reproductions
WU = [  # folder (plane stress), title, literature figure
    ("sent_tension_plane_stress", "SENT, tension", "Fig. 11"),
    ("sent_shear_plane_stress", "SENT, shear", "Fig. 13"),
    ("notched_bending_plane_stress", "notched three-point bending", "Fig. 16"),
]
# SENT tension under five evaluation protocols (not designs: a sequential map, light = coarsest); the length-scale run
# dashed grey
PROTO = [("120 × 6", "sent_tension_plane_stress", 0.80, "-"),
         ("120 × 30", "sent_tension_convergence/mesh200_steps120_sweeps30", 0.60, "-"),
         ("480 × 6", "sent_tension_convergence/mesh200_steps480_sweeps6", 0.40, "-"),
         ("480 × 30", "sent_tension_convergence/mesh200_steps480_sweeps30", 0.20, "-"),
         ("120 × 6, $\\ell$ = 0.010 mm", "sent_tension_convergence/mesh250_steps120_sweeps6", None, (0, (3.2, 1.6)))]


def load_run(d):
    s = json.loads((WU_DIR / d / "summary.json").read_text())
    a = np.loadtxt(WU_DIR / d / "curve.csv", delimiter=",", skiprows=1)     # step, displacement_mm, load, ...
    dmg = np.load(WU_DIR / d / "final_damage.npy") if (WU_DIR / d / "final_damage.npy").exists() else None
    return s, np.r_[0.0, a[:, 1]], np.r_[0.0, a[:, 2]], dmg


def wu_reference(wfig, n=24):
    """reference curve of Wu and Nguyen (2018): the vertices of the load path digitized from the vector graphics of
    their figure (mm and kN for SENT, N for TPB), thinned to about n points evenly spaced in normalized arc length,
    keeping the peak"""
    a = np.loadtxt(WU_DIR / f"reference_digitized_fig{wfig.split()[1]}.csv", delimiter=",", skiprows=1)
    x, y = a[:, 0], a[:, 1]
    xs, ys = x / x.max(), y / y.max()
    sarc = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    keep = {int(np.argmin(np.abs(sarc - t))) for t in np.linspace(0, sarc[-1], n)} | {int(np.argmax(y))}
    k = np.array(sorted(keep))
    return x[k], y[k], float(y.max())


def proto_curves():
    out = []
    for lab, d, x, ls in PROTO:
        sm, u, P, _ = load_run(d)
        assert abs(P.max() - sm["peak_load"]) < 1e-12, d
        out.append(dict(label=lab, u=u, P=P, col=ccm.oslo(x) if x is not None else st.GREY_M, ls=ls,
                        peak=float(P.max())))
    return out


def draw_wu():
    Z, INK = st.Z, st.INK
    FH, LEG = 2.18, 0.36
    fig = plt.figure(figsize=(7.2, FH))
    colw = 7.2 / 3
    for k, (d, title, wfig) in enumerate(WU):
        s, u, Pp, dmg = load_run(d)
        tpb = s["case"].startswith("tpb")
        sc = 1e3 if tpb else 1.0                                     # TPB in N, SENT in kN
        ax_x, ax_w, ax_y, ax_h = k * colw + 0.44, colw - 0.58, 0.53 + LEG, 0.89
        a = st.ax_in(fig, ax_x, ax_y, ax_w, ax_h)
        rx, ry, rpk = wu_reference(wfig)
        rpk_kn = rpk / 1e3 if tpb else rpk
        if k == 0:                                                   # SENT tension: the five protocols
            pc = proto_curves()
            assert np.array_equal(pc[0]["u"], u) and np.array_equal(pc[0]["P"], Pp)
            for z, c in enumerate(pc):
                a.plot(c["u"], c["P"], color=c["col"], lw=1.1, ls=c["ls"], zorder=3 + 0.1 * z,
                       solid_joinstyle="round")
            pk = [c["peak"] for c in pc]
            NUM["sent_tension_protocols"] = dict(peaks_kN={c["label"]: c["peak"] for c in pc}, ref_peak_kN=rpk_kn)
            a.set_ylim(0, 0.88)
            a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        else:
            a.plot(u, Pp * sc, color=st.NAVY, lw=1.3, zorder=3, solid_joinstyle="round")
            a.set_ylim(0, max(Pp.max() * sc, rpk) * 1.30)
        a.plot(rx, ry, "o", ms=3.4, mfc="white", mec=BOARD_INK, mew=0.75, zorder=4)
        a.set_xlim(0, u.max() * 1.02)
        a.tick_params(labelsize=Z.S, length=2.5, pad=1.5)
        a.set_xlabel("displacement u (mm)", fontsize=Z.B, labelpad=1.5)
        a.set_ylabel(f"load P ({'N' if tpb else 'kN'})", fontsize=Z.B, labelpad=2)
        a.set_title(title, fontsize=Z.TI, color=INK, loc="left", pad=11)
        a.text(0.0, 1.035, f"vs Wu & Nguyen 2018, {wfig}", transform=a.transAxes, fontsize=Z.S, color=INK,
               va="bottom")
        if tpb:
            a.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
        elif s["case"] == "sent_shear":
            a.set_xticks([0, 0.005, 0.010, 0.015, 0.020])
        else:
            a.set_xticks([0, 0.002, 0.004, 0.006])
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        if k == 0:                                                   # range over the five protocols
            r0, r1 = min(pk) / rpk_kn, max(pk) / rpk_kn
            a.text(0.04, 0.965, f"{r0:.2f}–{r1:.2f}×", transform=a.transAxes, fontsize=Z.L, color=INK,
                   fontweight="bold", ha="left", va="top")
            a.text(0.04, 0.815, f"peaks {min(pk):.3f}–{max(pk):.3f} vs {rpk:.3f} kN", transform=a.transAxes,
                   fontsize=Z.S, color=INK, ha="left", va="top")
        else:
            t = a.text(0.04, 0.965, f"{s['peak_load'] / rpk_kn:.2f}×", transform=a.transAxes, fontsize=Z.L,
                       color=st.NAVY, fontweight="bold", ha="left", va="top")
            fig.canvas.draw()
            bb = t.get_window_extent().transformed(a.transAxes.inverted())
            ours = f"{s['peak_load'] * sc:.1f}" if tpb else f"{s['peak_load']:.3f}"
            theirs = f"{rpk:.1f}" if tpb else f"{rpk:.3f}"
            a.text(bb.x1 + 0.03, bb.y0 + 0.012, f"peak {ours} vs {theirs} {'N' if tpb else 'kN'}",
                   transform=a.transAxes, fontsize=Z.S, color=INK, ha="left", va="bottom")
            NUM[d] = dict(peak=s["peak_load"], reference_peak=rpk_kn, ratio=s["peak_load"] / rpk_kn)
        ny, nx = dmg.shape
        if tpb:
            ins = a.inset_axes([0.60, 0.44, 0.38, 0.38 * ax_w / ax_h * (ny - 1) / (nx - 1)])
        else:
            sz = 0.31
            ins = st.ax_in(fig, ax_x + ax_w - sz, FH - 0.03 - sz, sz, sz)
        ins.add_patch(Rectangle((0, 0), nx - 1, ny - 1, fc=st.PAPER, ec="none", zorder=0))
        ins.imshow(dmg, cmap=st.DAMAGE, origin="lower", vmin=0, vmax=1, interpolation="bilinear", zorder=1)
        ins.set_xlim(0, nx - 1)
        ins.set_ylim(0, ny - 1)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_color(st.MUTE)
            sp.set_linewidth(0.6)
        if tpb:
            ins.set_title("final damage", fontsize=Z.S, color=INK, pad=1.5)
        else:
            ins.text(-0.06, 1.0, "final\ndamage", transform=ins.transAxes, fontsize=Z.S, color=INK, ha="right",
                     va="top", linespacing=1.0)
    h1 = Line2D([], [], color=st.NAVY, lw=1.3)
    h2 = Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec=BOARD_INK, mew=0.9)
    fig.legend([h1, h2], ["this solver, plane stress, 200 × 200 / 400 × 100 elements",
                          "Wu & Nguyen 2018 (b = 0.010 mm SENT, 0.02 mm TPB), from their figures' vector paths"],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False, fontsize=Z.S,
               handlelength=1.8, labelspacing=0.25)
    hp = [Line2D([], [], color=c["col"], lw=1.3, ls=c["ls"]) for c in pc]
    fig.text(0.10 / 7.2, 0.385 / FH, "SENT tension, steps × sweeps:", fontsize=Z.S, color=INK, ha="left",
             va="center")
    fig.legend(hp, [c["label"] for c in pc], loc="center left", bbox_to_anchor=(1.66 / 7.2, 0.385 / FH), ncol=5,
               frameon=False, fontsize=Z.S, handlelength=1.8, columnspacing=1.1, handletextpad=0.4, borderaxespad=0)
    return fig


# ------------------------------------------------------------------ V-notch twins
CRAX, STIFF = st.GREY_D, st.GREY_M                # twins are benchmark structures: neutral (as Fig. 2a)
FIELD = {CRAX: st.mix(st.GREY_D, "#ffffff", 0.25), STIFF: st.GREY_L}
TW_SIMP = LinearSegmentedColormap.from_list("tw_simp", ["#ffffff", st.GREY_M])
TW_CRAX = LinearSegmentedColormap.from_list("tw_crax", ["#ffffff", st.GREY_D])
SAMPLES = ("0", "1", "2", "3")


def twin_curves(run, prob, variant):
    """{sample: (u, |R|)} with the origin prepended"""
    out = {}
    for r in ds.read_csv(st.DATA / "standard_problems" / "curves.csv"):
        if (r["evaluation_run"], r["problem"], r["variant"]) == (run, prob, variant):
            out.setdefault(r["sample"], []).append((int(r["step"]), float(r["displacement"]), float(r["reaction"])))
    res = {}
    for s, v in out.items():
        v.sort()
        res[s] = (np.r_[0.0, [x[1] for x in v]], np.r_[0.0, np.abs([x[2] for x in v])])
    return res


def draw_vnotch():
    Z, INK = st.Z, st.INK
    F2.ALL_TWINS.clear()
    R = F2.twin_ratios()
    r = {x["label"]: x for x in R}["V-notch TPB"]
    S = twin_curves(r["ref_run"], r["problem"], "stiffness_twin")
    C = twin_curves(r["run"], r["problem"], r["variant"])
    p0 = S["det"][1].max()
    fig = plt.figure(figsize=(4.45, 2.48))
    a = st.ax_in(fig, 0.42, 0.38, 2.50, 1.62)
    for D, c in ((S, STIFF), (C, CRAX)):
        for s in SAMPLES:
            u, Pp = D[s]
            a.plot(u * 1e3, Pp / p0, color=FIELD[c], lw=0.8, zorder=2)
        u, Pp = D["det"]
        a.fill_between(u * 1e3, 0, Pp / p0, color=c, alpha=0.08, lw=0, zorder=1)
        a.plot(u * 1e3, Pp / p0, color=c, lw=1.7, zorder=3)
        j = int(np.argmax(Pp))
        a.plot(u[j] * 1e3, Pp[j] / p0, "o", ms=4.0, color=c, mec="white", mew=0.7, zorder=4)
    us, Ps = S["det"]
    uc, Pc = C["det"]
    js, jc = int(np.argmax(Ps)), int(np.argmax(Pc))
    top = max(Pp.max() for _, Pp in C.values()) / p0
    a.set_xlim(0, 6.0)
    a.set_ylim(0, top * 1.22)
    a.tick_params(labelsize=Z.B, length=2.5, pad=1.5)
    a.set_xlabel(r"load-point displacement u / L  ($\times 10^{-3}$)", fontsize=Z.B, labelpad=1.5)
    a.set_ylabel("load / SIMP-twin peak (deterministic field)", fontsize=Z.S, labelpad=2)
    ua = 2.3
    pa = float(np.interp(ua, uc * 1e3, Pc / p0))
    a.annotate("CRAX twin", xy=(ua, pa), xytext=(0.25, pa + 0.75), fontsize=Z.B, color=INK, fontweight="bold",
               ha="left", va="center", arrowprops=dict(arrowstyle="-", color=CRAX, lw=0.6, shrinkA=1, shrinkB=3))
    a.annotate("SIMP twin", xy=(us[js] * 1e3, Ps[js] / p0), xytext=(us[js] * 1e3 + 0.9, Ps[js] / p0 + 0.62),
               fontsize=Z.B, color=INK, fontweight="bold", ha="left", va="center",
               arrowprops=dict(arrowstyle="-", color=STIFF, lw=0.6, shrinkA=1, shrinkB=3))
    hs = [Line2D([], [], color=CRAX, lw=1.7), Line2D([], [], color=FIELD[CRAX], lw=0.8),
          Line2D([], [], color=STIFF, lw=1.7), Line2D([], [], color=FIELD[STIFF], lw=0.8)]
    a.legend(hs, ["CRAX twin, deterministic field", "CRAX twin, each of the 4 fields",
                  "SIMP twin, deterministic field", "SIMP twin, each of the 4 fields"],
             loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=Z.S, frameon=False, handlelength=1.6,
             handletextpad=0.4, labelspacing=0.3, borderaxespad=0.2)
    fig.text(0.0, 0.985, "V-notch three-point bending: load curves of the twins", fontsize=Z.TI, color=INK, va="top")
    fig.text(0.0, 0.925, f"CRAX twin = {r['recipe']}; shaded = work in the deterministic field\n"
             f"deterministic field, CRAX ÷ SIMP:  work ×{r['work']['det']:.2f},  "
             f"peak ×{r['peak_load']['det']:.2f},  u at peak ×{uc[jc] / us[js]:.2f}", fontsize=Z.S,
             color=INK, va="top", linespacing=1.3)
    key, view = "tpb", F2.B_PROBLEMS[0][2]
    iw = 1.25
    ih = iw * (view[3] - view[2]) / (view[1] - view[0])
    for j, (run, variant, cm_, name) in enumerate(((r["run"], r["variant"], TW_CRAX, "CRAX twin"),
                                                   (r["ref_run"], "stiffness_twin", TW_SIMP, "SIMP twin"))):
        z = F2.field_file(run, r["problem"], variant)
        rho, E = F2.elem_damage(z)
        y0 = (1.32, 0.38)[j]
        b = st.ax_in(fig, 3.10, y0, iw, ih)
        ext = [0, float(z["width"]), 0, float(z["height"])]
        b.imshow(**st.hi(b, rho, extent=ext), cmap=cm_, origin="lower", vmin=0, vmax=1, zorder=1)
        b.imshow(**st.hi(b, E, extent=ext), cmap=st.DAMAGE, origin="lower", vmin=0, vmax=1, zorder=2)
        F2.outline(b, key)
        F2.draw_bcs(b, key, z)
        b.set_xlim(view[0], view[1])
        b.set_ylim(view[2], view[3])
        b.set_aspect("equal")
        b.axis("off")
        b.text(0.0, 1.02, name, transform=b.transAxes, fontsize=Z.B, color=INK, fontweight="bold", va="bottom")
    fig.text(3.10 / 4.45, 0.33 / 2.48, "deterministic field; red, final damage", fontsize=Z.S, color=INK, va="top")
    NUM["vnotch"] = dict(work_det=float(r["work"]["det"]), peak_det=float(r["peak_load"]["det"]),
                         recipe=r["recipe"], u_ratio=float(uc[jc] / us[js]))
    return fig


def main():
    st.render(draw_wu, "si_fig03_wu_nguyen", st.SI_TEXTWIDTH, 0.92, extra=SI_RC)
    st.render(draw_vnotch, "si_fig03_vnotch_twins", 0.80 * st.SI_TEXTWIDTH, 1.117, extra=SI_RC)
    st.write_numbers("si_fig03_reproductions", NUM)


if __name__ == "__main__":
    main()
