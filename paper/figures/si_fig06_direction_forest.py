#!/usr/bin/env python3
"""SI Fig. S6, CRAX-WΩ against every design over all 12 directions x 16 realizations: ratio CRAX-WΩ / design of the
omnidirectional mean, of the worst-direction mean and of CVaR_0.5 over all simulations, with paired 95 % bootstrap
intervals (mean, CVaR) or Holm-adjusted sign-flip P values (worst direction), and their values.

Data: data/directional/rose_statistics.json (designs.<key>.vs_womega), read, not recomputed.
Output: out/si_fig06_direction_forest.pdf / .png (drawn at the SI text width, printed 1:1).
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import datasets as ds
import style as st

NAME = "si_fig06_direction_forest"
ANCHOR = "crax_womega"
GROUPS = [["squashed_honeycomb", "running_bond", "regular_hexagon", "voronoi_foam"],
          ["simp_komega", "simp_ku", "simp_ku_lv"], ["crax_wu", "crax_wu_lv"]]
STATS = ["omni_mean", "worst", "cvar50_all"]
XR = (0.87, 2.55)
MS = 5.0


def pc_txt(x):
    return f"{100 * x:+.1f} %".replace("-", "−")


def ci_txt(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]".replace("-", "−")


def p_txt(p):
    if p < 1e-3:
        return "P < 10$^{-3}$"
    return f"P = {p:.3f}" if p < 0.1 else f"P = {p:.2f}"


def draw():
    J = ds.rose_statistics()
    TEXT, MUTE, RULE, TIE = st.TEXT, st.MUTE, st.RULE, st.TIE
    FS_BODY, FS_SMALL, FS_TITLE = st.BODY, st.SMALL, st.TITLE
    W = st.SI_TEXTWIDTH
    pitch, ggap = 0.18, 0.08
    nrows = sum(len(g) for g in GROUPS)
    hplot = nrows * pitch + (len(GROUPS) - 1) * ggap
    yb = 0.88
    H = yb + hplot + 0.62
    fig = plt.figure(figsize=(W, H))
    B = st.Box(fig)
    xl0, blk = 1.28, (W - 1.28 - 0.02) / 3
    pw, tg = 0.50, 0.05
    xmark, xname = 0.08, 0.18
    ypos, seps, y = {}, [], hplot - pitch / 2
    for gi, g in enumerate(GROUPS):
        for k in g:
            ypos[k] = y
            y -= pitch
        if gi < len(GROUPS) - 1:
            seps.append(y + pitch / 2 - ggap / 2)
            y -= ggap
    res_col = st.color(ANCHOR)
    heads = {"omni_mean": "mean [95 % CI]", "worst": "worst direction", "cvar50_all": "CVaR$_{0.5}$ [95 % CI]"}
    for c, m in enumerate(STATS):
        x = xl0 + c * blk
        a = B.ax(x, yb, pw, hplot)
        a.set_xscale("log")
        a.set_xlim(*XR)
        a.set_ylim(0, hplot)
        a.xaxis.set_major_locator(FixedLocator([1, 1.5, 2]))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        for v in (1.5, 2.0):
            a.axvline(v, color=RULE, lw=0.6, zorder=0)
        a.axvline(1, color=MUTE, lw=1.1, zorder=1)
        for s_ in seps:
            a.axhline(s_, color=RULE, lw=0.6, zorder=0)
        a.tick_params(axis="x", length=2.2, pad=1.5)
        B.text(x, yb + hplot + 0.05, heads[m], fontsize=FS_TITLE, color=TEXT, ha="left", va="bottom")
        for g in GROUPS:
            for k in g:
                v = J["designs"][k]["vs_womega"][m]
                yy = ypos[k]
                if v["rel"] is None:
                    B.text(x + pw + tg, yb + yy, "undefined (design ≈ 0)", fontsize=FS_SMALL, color=TEXT, va="center")
                    continue
                if m == "worst":
                    p = v.get("p_holm", v["p"])
                    res = p < 0.05
                    txt = f"{pc_txt(v['rel'])}, {p_txt(p)}" + ("" if "p_holm" in v else "*")
                else:
                    res = not (v["ci"][0] <= 0 <= v["ci"][1])
                    txt = f"{pc_txt(v['rel'])} {ci_txt(v['ci'])}"
                col = res_col if res else TIE
                if m != "worst":
                    lo, hi = 1 + v["ci"][0], 1 + v["ci"][1]
                    a.plot([lo, hi], [yy, yy], color=col, lw=2.0, solid_capstyle="butt", zorder=3)
                    for xv in (lo, hi):
                        a.plot([xv, xv], [yy - 0.045, yy + 0.045], color=col, lw=0.8, zorder=3)
                a.plot([1 + v["rel"]], [yy], "o", ms=3.8 if m == "worst" else 3.4, color=col, mec="white", mew=0.6,
                       zorder=4)
                B.text(x + pw + tg, yb + yy, txt, fontsize=FS_SMALL, color=TEXT, va="center")
    for g in GROUPS:
        for k in g:
            yy = yb + ypos[k]
            B.marker(xmark, yy, marker="o", ms=MS * 0.9, mfc=st.color(k), mec="white", mew=0.4)
            B.text(xname, yy, st.label(k) + ("$^{\\dagger}$" if k == "regular_hexagon" else ""), fontsize=FS_BODY,
                   ha="left", va="center", color=st.color(k))
    for s_ in seps:
        B.hline(0.03, W - 0.02, yb + s_, color=RULE, lw=0.6)
    B.text(0.03, H - 0.01, "CRAX-WΩ relative to each design over all 12 directions × 16 realizations\n"
           "(CRAX-WΩ ÷ design; numbers: CRAX-WΩ ÷ design − 1)", fontsize=FS_TITLE, color=TEXT, va="top",
           linespacing=1.15)
    B.text(xl0 + pw / 2, yb - 0.25, "CRAX-WΩ ÷ design (log scale)", fontsize=FS_BODY, color=TEXT, ha="left",
           va="top")
    B.text(0.03, 0.39, "Bars, paired 95 % bootstrap CI (mean, CVaR$_{0.5}$); worst direction, no interval, sign-flip P, "
           "Holm-adjusted over the canonical", fontsize=FS_BODY, color=TEXT, va="center")
    B.text(0.03, 0.245, "and SIMP references (*unadjusted, CRAX rows).", fontsize=FS_BODY, color=TEXT, va="center")
    B.marker(0.08, 0.10, marker="o", ms=3.6, mfc=TIE, mec="white", mew=0.6)
    B.text(0.15, 0.10, "grey markers: CI includes 0 or P ≥ 0.05.   $^{\\dagger}$Own realizations, unpaired comparison.",
           fontsize=FS_BODY, color=TEXT, va="center")
    return fig


def main():
    st.apply()
    st.save_figure(draw(), NAME, pdf_dpi=100)


if __name__ == "__main__":
    main()
