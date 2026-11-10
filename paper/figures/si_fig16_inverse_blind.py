#!/usr/bin/env python3
"""SI Fig. S16, blind identification of all six parameters (E, G_c, f_t, CoV, l_c, rho): (a) the method, (b) relative
error of each parameter along Adam and the Newton polish, with and without the 2 x 2 supercell, (c) observed and fresh
model pools at the estimate, (d) identifiability: eigenvalues of the summed Gauss-Newton curvature of every specimen
combination and the components of its weakest direction.

Data: data/inverse_identification/blind/ and designs/crax_womega/design.npy (schematic); see inverse_identification.py.
Output: out/si_fig16_inverse_blind.pdf / .png (natural size).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import inverse_identification as II
import style as st

NAME = "si_fig16_inverse_blind"
K = II.K
C_SSW = II.NAVY                                    # run with the supercell
C_SW = "#000000"                                   # run without the supercell: black, dashed
LS_SW = (0, (4.0, 1.6))
CCOL = {("S1", "W1"): C_SW, ("S1", "S2", "W1"): C_SSW}


def traj(a, key, H3, first=False, left=True, bottom=True):
    a.set_xscale("function", functions=(II._fwd, II._inv))
    a.axvspan(II.N_ADAM + 0.5, 170.5, color=II.PAPER, lw=0, zorder=0)
    a.axhspan(-5, 5, color=II.BAND, lw=0, zorder=0.5)
    a.axhline(0, color=K, lw=0.6, zorder=1)
    for run, col, ls in (("SW", C_SW, LS_SW), ("SSW", C_SSW, "-")):
        h = H3[run]
        a.plot(h["adam"]["iter"], h["adam"][key], color=col, lw=0.9, ls=ls, zorder=3)
        pe, pv = h["polish"]["eval"], h["polish"][key]
        a.plot(pe, pv, marker="o", color=col, lw=0.9, ls=ls, ms=2.4, mew=0, zorder=4)
        a.plot([h["adam"]["iter"][-1], pe[0]], [h["adam"][key][-1], pv[0]], ":", color=col, lw=0.7, zorder=3)
        a.plot(pe[0], pv[0], "o", ms=4.6, mfc="white", mec=col, mew=0.9, zorder=5)
        a.plot([pe[-1], 170], [pv[-1], pv[-1]], ":", color=col, lw=0.7, zorder=3)
        a.plot(170, pv[-1], "*", ms=7.5, color=col, mec="white", mew=0.4, zorder=6, clip_on=False)
    if key == "rho":
        rb = 100 * (0.95 / II.TRUTH["rho"] - 1)
        a.axhline(rb, color=C_SW, lw=0.6, ls=(0, (3, 2)), zorder=1)
        a.text(100, rb * 1.13, r"bound $\rho$ = 0.95", fontsize=II.SMALL, color=K, va="bottom", ha="center")
    a.set_yscale("symlog", linthresh=5, linscale=0.5)
    a.set_ylim(-95, 95)
    a.yaxis.set_major_locator(FixedLocator([-50, -5, 0, 5, 50]))
    a.yaxis.set_major_formatter(FixedFormatter(["−50", "−5", "0", "5", "50"] if left else [""] * 5))
    a.yaxis.set_minor_locator(FixedLocator([-20, 20]))
    a.set_xlim(0, 171)
    a.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 160, 170]))
    a.xaxis.set_major_formatter(FixedFormatter(["0", "50", "100", "150", "10", "20"] if bottom else [""] * 6))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_title(II.PLAB[key], loc="left", fontsize=II.TITLE, color=K, pad=2)
    if first:
        a.text(75, 104, "Adam", fontsize=II.SMALL, color=K, ha="center", va="bottom")
        a.text(160.5, 104, "polish", fontsize=II.SMALL, color=K, ha="center", va="bottom")
    if left:
        a.set_ylabel("relative error (%)", labelpad=1)


def draw():
    Wf, Hf = 7.0, 7.75
    fig = plt.figure(figsize=(Wf, Hf))
    H3 = {r: II.history3(r) for r in II.RUNS3}
    R = II.jload(II.DB / II.RUNS3["SSW"][0] / "result.json")
    ha_ = 2.40
    ya = Hf - ha_
    II.schematic(fig, ya, ha_, accent="#000000", shade="#c9c9c9")
    II.plabel(fig, 0.0, Hf - 0.02, "a")
    x0, wb, gx = 0.55, 1.95, 0.27
    hb = 0.84
    yb1 = ya - 0.58 - hb
    yb2 = yb1 - hb - 0.34
    for i, key in enumerate(II.PN):
        r_, c_ = divmod(i, 3)
        a = II.axin(fig, x0 + c_ * (wb + gx), yb1 if r_ == 0 else yb2, wb, hb)
        traj(a, key, H3, first=(i == 0), left=(c_ == 0), bottom=(r_ == 1))
    fig.text(0.5 + 0.25 / Wf, (yb2 - 0.20) / Hf, "Adam iteration (white)  |  Newton-polish evaluation (shaded)",
             ha="center", va="top", fontsize=II.BODY, color=K)
    II.plabel(fig, 0.0, ya - 0.06, "b")
    hd = [Line2D([], [], color=C_SSW, lw=1.2, label="solid + solid 2×2 + CRAX-W$\\Omega$"),
          Line2D([], [], color=C_SW, lw=1.2, ls=LS_SW, label="solid + CRAX-W$\\Omega$"),
          Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec="#6b7280", mew=0.9, label="Polyak mean"),
          Line2D([], [], ls="none", marker="*", ms=7.5, color="#6b7280", label="estimate"),
          Rectangle((0, 0), 1, 1, fc=II.BAND, ec="none", label="±5 %")]
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.30 / Wf, (ya - 0.10) / Hf), ncol=5,
               frameon=False, fontsize=II.BODY, handlelength=1.9, columnspacing=0.9, handletextpad=0.35,
               borderaxespad=0)
    yc, wc = 0.42, 1.08
    xs = [0.55, 0.55 + wc + 0.30, 0.55 + 2 * (wc + 0.30)]
    ytop = yb2 - 0.44
    hc = ytop - 0.50 - yc
    for k, s in enumerate(["S1", "S2", "W1"]):
        a = II.axin(fig, xs[k], yc, wc, hc)
        II.fitscatter(a, s, R, left=(k == 0))
    II.plabel(fig, 0.0, ytop, "c")
    hc_ = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="none", mec=II.C_OBS, mew=0.6, label="48 observed"),
           Line2D([], [], ls="none", marker="o", ms=3.2, color=II.C_VAL, mew=0, label=r"32 fresh at $\hat{\theta}$"),
           Line2D([], [], ls="none", marker="x", ms=3.4, color=II.C_START, mew=0.8,
                  label=r"32 at start (P $\leq$ 10$^{-4}$)")]
    fig.legend(handles=hc_, loc="upper left", bbox_to_anchor=(0.30 / Wf, (ytop - 0.02) / Hf), ncol=3,
               frameon=False, fontsize=II.BODY, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
    xd, wd = 5.00, 1.98
    ah = II.axin(fig, xd, yc + 0.05, wd, 0.74)
    ae = II.axin(fig, xd, yc + 0.98, wd, ytop - 0.26 - (yc + 0.98))
    II.ident_panels(ae, ah, CCOL)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.6, mfc="#6b7280", mew=0, label="positive"),
                        Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#6b7280", mew=0.9,
                               label="negative")],
               loc="upper left", bbox_to_anchor=((xd - 0.30) / Wf, (ytop - 0.02) / Hf), ncol=2, frameon=False,
               fontsize=II.BODY, handletextpad=0.05, columnspacing=0.8, borderaxespad=0)
    II.plabel(fig, xd - 0.58, ytop, "d")
    return fig


def main():
    st.render(draw, NAME, None, 1.0, tight=False, extra=II.RC)


if __name__ == "__main__":
    main()
