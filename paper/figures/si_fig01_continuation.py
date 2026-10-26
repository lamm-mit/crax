#!/usr/bin/env python3
"""SI Fig. S1, optimization histories of CRAX-WΩ, CRAX-WU and CRAX-WU-LV: (a) projection sharpness beta, (b) grey
fraction of the physical density, (c) batch CVaR_0.5 of the normalized work (rolling mean over 25 iterations).

Data: data/optimization/traces/<key>.csv (one row per MMA iteration).
Output: out/si_fig01_continuation.pdf / .png (drawn for the SI text width, 6.5 in).
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

import style as st

NAME = "si_fig01_continuation"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def draw():
    Z = st.Z
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={"wspace": 0.42})
    for k in ("crax_womega", "crax_wu", "crax_wu_lv"):
        rows = read_csv(st.DATA / "optimization" / "traces" / f"{k}.csv")
        it = np.array([int(r["iteration"]) for r in rows])
        c = st.color(k)
        axs[0].semilogy(it, [float(r["beta"]) for r in rows], color=c, lw=1.1, label=st.label(k))
        axs[1].semilogy(it, [max(float(r["physical_rho_gray_frac"]), 1e-4) for r in rows], color=c, lw=1.0)
        L = np.array([float(r["loss"]) for r in rows])
        n = 25
        Ls = np.convolve(L, np.ones(n) / n, mode="valid")
        axs[2].plot(it[n - 1:], -Ls, color=c, lw=1.0)
    axs[0].set_ylabel("projection sharpness $\\beta$")
    axs[1].set_ylabel("grey fraction ($0.05 < \\hat{\\rho} < 0.95$)")
    axs[2].set_ylabel("batch CVaR$_{0.5}$ of $W/W_{\\mathrm{ref}}$ (rolling 25)")
    for ax, letter in zip(axs, "abc"):
        ax.set_xlabel("MMA iteration")
        st.ax_letter(ax, letter, dx=-0.3)
    axs[0].legend(frameon=False, fontsize=Z.S, loc="lower right")
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.078, extra=SI_RC)


if __name__ == "__main__":
    main()
