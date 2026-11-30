#!/usr/bin/env python3
"""SI Fig. S6, scale transfer: (a) specific work per cell and (b) specific peak stress per cell against the size of the
periodic supercell (1 x 1 to 16 x 16 cells), mean +- s.e. over 4 realizations, uniaxial strain along x.

Data: data/scale_transfer/scale_ladder.csv (per-realization rows in supercell_rows.csv). The two designs re-optimized at
the certification discretization are not drawn.
Output: out/si_fig06_scale_transfer.pdf / .png (drawn at the SI text width).
"""
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as st

NAME = "si_fig06_scale_transfer"
RC = {"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4,
      "ytick.major.size": 2.4, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "lines.solid_capstyle": "butt"}
ORDER = ["crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon",
         "simp_komega", "simp_ku"]                  # legend order of the former main-text ladder
SIZES = [1, 2, 4, 8, 16]
W, H = 6.5, 2.30
DODGE = 0.16                                        # total horizontal spread of the designs, in log4 units


def rows():
    seen = {}
    with open(st.DATA / "scale_transfer" / "scale_ladder.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["design"] in ORDER:
                seen.setdefault(r["design"], {})[int(round(math.sqrt(int(r["cells"]))))] = r
    return seen


def main():
    st.apply(RC)
    seen = rows()
    keys = [k for k in ORDER if k in seen]
    fig = plt.figure(figsize=(W, H))
    B = st.Box(fig)
    ax_w, ax_h, y0 = 1.95, H - 0.40 - 0.12, 0.40
    axa = B.ax(0.52, y0, ax_w, ax_h)
    axb = B.ax(0.52 + ax_w + 0.62, y0, ax_w, ax_h)
    num = {}
    for j, k in enumerate(keys):
        d = (j - (len(keys) - 1) / 2) / (len(keys) - 1) * DODGE
        ns = sorted(seen[k])
        xs = [n * n * 4 ** d for n in ns]
        num[st.label(k)] = {}
        for ax, col, se in ((axa, "spec_work_per_cell_x1e3", "se_work"), (axb, "spec_peak_per_cell", "se_peak")):
            v = [float(seen[k][n][col]) for n in ns]
            e = [float(seen[k][n][se]) for n in ns]
            ax.errorbar(xs, v, yerr=e, fmt="none", ecolor=st.color(k), elinewidth=0.6, capsize=0, zorder=2)
            ax.plot(xs, v, "-", color=st.color(k), lw=1.0, zorder=3)
            ax.plot(xs, v, "o", ms=3.4, color=st.color(k), mec="white", mew=0.5, zorder=4)
            num[st.label(k)][col] = dict(sizes=[f"{n}x{n}" for n in ns], mean=v, se=e)
    for ax in (axa, axb):
        ax.set_xscale("log", base=4)
        ax.set_xlim(0.72, 355)
        ax.set_xticks([n * n for n in SIZES])
        ax.set_xticklabels([f"{n}×{n}" for n in SIZES])
        ax.minorticks_off()
        ax.tick_params(length=2.4, pad=2.0)
        ax.set_xlabel("supercell (cells)", labelpad=1.5)
        ax.grid(axis="y", color=st.RULE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    axa.set_ylim(0, 1.15)
    axa.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axa.set_ylabel("specific work per cell (×10$^{-3}$)", labelpad=2)
    axb.set_ylim(0, 0.28)
    axb.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    axb.set_ylabel("specific peak stress per cell", labelpad=2)
    for ch, x in (("a", 0.0), ("b", 0.52 + ax_w + 0.12)):
        B.text(x, H - 0.02, ch, fontsize=st.LETTER, fontweight="bold", va="top", ha="left", color=st.TEXT)
    hs = [Line2D([], [], color=st.color(k), lw=1.0, marker="o", ms=3.4, mec="white", mew=0.5) for k in keys]
    xl = 0.52 + 2 * ax_w + 0.62 + 0.10
    fig.legend(hs, [st.label(k) for k in keys], loc="upper left", bbox_to_anchor=(xl / W, (y0 + ax_h) / H),
               frameon=False, fontsize=st.BODY, handlelength=1.5, handletextpad=0.4, labelspacing=0.45,
               borderaxespad=0, borderpad=0)
    st.save_figure(fig, NAME)
    st.write_numbers(NAME, num)


if __name__ == "__main__":
    main()
