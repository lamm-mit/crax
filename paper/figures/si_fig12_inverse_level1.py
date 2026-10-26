#!/usr/bin/env python3
"""SI Fig. S12, inverse identification, level 1: E, G_c and f_t identified from four archived CRAX-WΩ histories by
Adam from a start at E -7 %, G_c -7 %, f_t +15 %, then an L-BFGS polish from Adam's best iterate: (a) |relative error|
of the three parameters, (b) misfit, against the forward + adjoint evaluation.

Data: data/inverse_identification/level1_archived_histories/{adam,lbfgs_polish}/history.csv.
Output: out/si_fig12_inverse_level1.pdf / .png.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as st

NAME = "si_fig12_inverse_level1"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
NAVY, CORAL, SOFT = st.NAVY, st.CORAL, st.SOFT      # the two stages (not designs)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def draw():
    Z = st.Z
    ii = st.DATA / "inverse_identification" / "level1_archived_histories"
    stages = [("Adam", ii / "adam" / "history.csv", NAVY),
              ("L-BFGS polish from Adam's best iterate", ii / "lbfgs_polish" / "history.csv", CORAL)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.38})
    x0 = 0
    PROP = (("E_rel", "$E$", "o"), ("Gc_rel", "$G_c$", "s"), ("ft_rel", "$f_t$", "^"))
    for si, (lb, p, col) in enumerate(stages):
        rows = read_csv(p)
        ev = np.array([int(r["eval"]) for r in rows])
        ev = ev - ev.min() + 1 + x0
        for k, plab, mk in PROP:
            v = np.abs(np.array([float(r[k]) for r in rows])) * 100
            a.semilogy(ev, v, "-", marker=mk, ms=3.0, lw=0.9, color=col, mec="white", mew=0.3,
                       label=plab if si == 0 else None, alpha=0.95)
        J = np.array([float(r["loss"]) for r in rows])
        b.semilogy(ev, J, "-o", ms=3.0, lw=1.0, color=col, mec="white", mew=0.3, label=lb)
        if si == 0:                     # the polish restarts from Adam's best iterate, not its last
            ib = int(np.argmin(J))
            best = (ev[ib], J[ib], {k: abs(float(rows[ib][k])) * 100 for k, _, _ in PROP})
            b.scatter([ev[ib]], [J[ib]], s=60, facecolor="none", edgecolor=CORAL, lw=1.0, zorder=5)
            b.annotate("best iterate", (ev[ib], J[ib]), textcoords="offset points", xytext=(0, -13), ha="center",
                       fontsize=Z.S, color=CORAL)
        else:
            b.plot([best[0], ev[0]], [best[1], J[0]], ls=":", color=col, lw=0.8)
            for k, _, mk in PROP:
                a.plot([best[0], ev[0]], [best[2][k], abs(float(rows[0][k])) * 100], ls=":", color=col, lw=0.6)
        for ax in (a, b):
            ax.axvspan(ev.min() - 0.5, ev.max() + 0.5, color=col, alpha=0.06, lw=0)
        x0 = ev.max()
    a.legend(handles=[Line2D([], [], color=SOFT, marker=mk, ls="none", ms=4, label=plab) for _, plab, mk in PROP],
             frameon=False, fontsize=Z.S, loc="lower left", ncol=3, handletextpad=0.2, columnspacing=0.8)
    a.set_xlabel("forward + adjoint evaluation")
    a.set_ylabel("|relative error| (%)")
    a.set_ylim(0.01, 60)
    b.axhline(6.7e-6, color=CORAL, lw=0.8, ls="--")
    b.text(1, 6.7e-6 * 1.35, "misfit at the true parameters", fontsize=Z.S, color=CORAL)
    b.set_xlabel("forward + adjoint evaluation")
    b.set_ylabel("misfit $J_1$")
    b.legend(frameon=False, fontsize=Z.S, loc="upper right")
    st.ax_letter(a, "a")
    st.ax_letter(b, "b")
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.08, extra=SI_RC)


if __name__ == "__main__":
    main()
