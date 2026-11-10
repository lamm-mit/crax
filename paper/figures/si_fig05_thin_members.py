#!/usr/bin/env python3
"""SI Fig. S5, thin members: (a) square-grid cells of n x n walls at solid fraction 0.35 (wall thickness t in units of
the phase-field length l), (b) ratios of CVaR_0.5 specific work under mesh refinement (B/A) and under halving l
(C/B) against t / l, for the work at 2 % strain (W_2) and to failure (W_f).

Data: data/verification/thin_wall_sweep.json; the grid cells are generated here (walls where x mod p < t, t chosen
by bisection for solid fraction 0.35).
Output: out/si_fig05_thin_members.pdf / .png.
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style as st

NAME = "si_fig05_thin_members"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
NAVY, CORAL = st.NAVY, st.CORAL                     # the two refinements (not designs)


def grid_cell(n, res=100, vf=0.35):
    """square grid of n x n cells: walls where x mod p < t, t bisected for solid fraction vf"""
    x = (np.arange(res) + 0.5) / res
    p = 1.0 / n
    make = lambda t: (((x % p) < t)[None, :] | ((x % p) < t)[:, None]).astype(float)
    lo, hi = 0.0, p
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if make(mid).mean() < vf else (lo, mid)
    return min((make(lo), make(hi)), key=lambda r: abs(r.mean() - vf))


def draw():
    Z, INK, MUTE, RULE = st.Z, st.INK, st.MUTE, st.RULE
    rows = json.loads((st.DATA / "verification" / "thin_wall_sweep.json").read_text())
    tl = np.array([r["t_el100"] for r in rows]) / 2.5
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.6], wspace=0.28)
    g0 = gs[0].subgridspec(1, 3, wspace=0.08)
    for j, n in enumerate((3, 8, 16)):
        ax = fig.add_subplot(g0[j])
        st.imshow_hi(ax, grid_cell(n), origin="upper", cmap=st.DESIGN, vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(RULE)
        r = next(rr for rr in rows if rr["n"] == n)
        ax.set_title(f"n = {n}\n$t$ = {r['t_el100'] / 2.5:.1f} $\\ell$", fontsize=Z.S, color=INK)
        if j == 0:
            st.ax_letter(ax, "a", dx=-0.25, dy=1.32)
    b = fig.add_subplot(gs[1])
    S = [("W2_B_over_A", "mesh  (B/A), $W_2$", NAVY, "o", "-"), ("Wf_B_over_A", "mesh  (B/A), $W_f$", NAVY, "o", ":"),
         ("W2_C_over_B", "$\\ell$ halved  (C/B), $W_2$", CORAL, "s", "-"),
         ("Wf_C_over_B", "$\\ell$ halved  (C/B), $W_f$", CORAL, "s", ":")]
    for k, lb, c, mk, ls in S:
        v = np.array([r[k] for r in rows])
        b.plot(tl, v, ls=ls, marker=mk, color=c, ms=4, lw=1.0, mec="white" if ls == "-" else c, mew=0.6,
               label=lb, mfc=c if ls == "-" else "white")
    b.axhline(1, color=MUTE, lw=0.7)
    b.axvline(1, color=RULE, lw=0.8, ls="--")
    b.text(0.98, 0.905, "$t = \\ell$", fontsize=Z.S, color=INK)
    b.set_xscale("log")
    b.set_xticks([0.4, 0.6, 1, 1.5, 2.6])
    b.set_xticklabels(["0.4", "0.6", "1", "1.5", "2.6"])
    b.minorticks_off()
    b.invert_xaxis()
    b.set_xlabel("wall thickness $t/\\ell$  (thinner →)")
    b.set_ylabel("ratio of CVaR$_{0.5}$ specific work")
    b.set_ylim(0.9, 1.4)
    b.legend(frameon=False, fontsize=Z.S, loc="upper center", ncol=2, columnspacing=1.2)
    st.ax_letter(b, "b", dx=-0.13)
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.15, extra=SI_RC)


if __name__ == "__main__":
    main()
