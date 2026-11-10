#!/usr/bin/env python3
"""SI Fig. S10, virtual compact-tension roses: K_Q / sqrt(d) (a, b; d = area-weighted mean pore diameter) and K_Q (c, d)
against the load direction at l_ch/L = 1.64 (a, c) and 0.103 (b, d), mean of 4 realizations; band = 95 % t interval of
CRAX-WΩ. Directions 0-150 deg were simulated; 180-330 deg mirror them.

Data: data/cracked_specimens/compact_tension_summary.csv.
Output: out/si_fig10_compact_tension_roses.pdf / .png.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats

import style as st

NAME = "si_fig10_compact_tension_roses"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
ORDER = ["crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon",
         "crax_mwomega"]
T3 = float(stats.t.ppf(0.975, 3))
INCLUDE_W = 0.92 * st.SI_TEXTWIDTH


def draw():
    Z, INK, MUTE, RULE = st.Z, st.INK, st.MUTE, st.RULE
    with open(st.DATA / "cracked_specimens" / "compact_tension_summary.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    data = {}
    for r in rows:
        data.setdefault((r["regime"], r["design"]), []).append(
            (float(r["phi"]), float(r["K_norm"]), float(r["K_norm_se"]), float(r["K_abs"]), float(r["K_abs_se"]),
             int(r["n"])))
    fig = plt.figure(figsize=(7.0, 6.2))
    pos = {(0, 0): [0.04, 0.53, 0.36, 0.37], (0, 1): [0.43, 0.53, 0.36, 0.37],
           (1, 0): [0.04, 0.07, 0.36, 0.37], (1, 1): [0.43, 0.07, 0.36, 0.37]}
    handles = {}
    for j, (reg, title) in enumerate((("production", "brittleness used in optimization\n$\\ell_{ch}/L$ = 1.64"),
                                      ("printed", "earlier printed-brittleness estimate\n$\\ell_{ch}/L$ = 0.103"))):
        for i, (cc, ylab) in enumerate(((1, "$K_Q/\\sqrt{d}$"), (3, "$K_Q$"))):
            ax = fig.add_axes(pos[(i, j)], projection="polar")
            ax.set_theta_zero_location("E")
            ax.set_theta_direction(1)
            rmax = 0
            for k in ORDER:
                if (reg, k) not in data:
                    continue
                v = sorted(data[(reg, k)])
                phi = np.array([x[0] for x in v])
                m = np.array([x[cc] for x in v])
                se = np.array([x[cc + 1] for x in v])
                th = np.deg2rad(np.r_[phi, phi + 180.0, phi[0]])
                rr, hh = np.r_[m, m, m[0]], np.r_[se, se, se[0]] * T3
                anc = k == "crax_womega"
                c = st.color(k)
                if anc:
                    ax.fill_between(th, rr - hh, rr + hh, color=c, alpha=0.22, lw=0, zorder=1)
                ln, = ax.plot(th, rr, color=c, lw=1.7 if anc else 1.0, ls="-", zorder=5 if anc else 3)
                ax.scatter(np.deg2rad(np.r_[phi, phi + 180.0]), np.r_[m, m], s=9 if anc else 6, color=c,
                           edgecolor="white", lw=0.3, zorder=6 if anc else 4, marker="o")
                handles[st.label(k)] = ln
                rmax = max(rmax, float((rr + (hh if anc else 0)).max()))
            ax.set_ylim(0, rmax * 1.08)
            ax.set_thetagrids(range(0, 360, 30),
                              labels=["0°", "30°", "60°", "90°", "120°", "150°", "", "", "", "", "", ""])
            ax.tick_params(axis="x", labelsize=Z.S, pad=0)
            ax.tick_params(axis="y", labelsize=Z.S, labelcolor=INK)
            ax.set_rlabel_position(247)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.set_yticks([t for t in ax.get_yticks() if 0 < t <= rmax * 1.08])
            ax.grid(color=RULE, lw=0.6)
            ax.spines["polar"].set_color(MUTE)
            ax.spines["polar"].set_linewidth(0.6)
            if i == 0:
                fig.text(pos[(i, j)][0] + pos[(i, j)][2] / 2, 0.985, title, ha="center", va="top", fontsize=Z.B,
                         color=INK, linespacing=1.1)
            fig.text(pos[(i, j)][0] - 0.005, pos[(i, j)][1] + pos[(i, j)][3] - 0.01, ylab, fontsize=Z.B, color=INK,
                     va="top")
            fig.text(pos[(i, j)][0] - 0.03, pos[(i, j)][1] + pos[(i, j)][3] + 0.02, "ab"[j] if i == 0 else "cd"[j],
                     fontsize=Z.L, fontweight="bold", va="bottom", color=INK)
    names = [st.label(k) for k in ORDER if st.label(k) in handles]
    fig.legend([handles[n] for n in names], names, loc="upper left", bbox_to_anchor=(0.785, 0.90), fontsize=Z.S,
               frameon=False, handlelength=1.9, labelspacing=0.4, handletextpad=0.5, borderaxespad=0)
    fig.text(0.785, 0.62, "band: 95 % t interval\nof CRAX-WΩ\n(4 realizations)\n\ndirections 0-150°\nsimulated; 180-330°\n"
             "mirror them\n(uniaxial load)", fontsize=Z.S, color=INK, va="top")
    fig.text(0.785, 0.36, "CRAX-MWΩ was\nsimulated only at\n$\\ell_{ch}/L$ = 0.103,\nwhere it was optimized",
             fontsize=Z.S, color=INK, va="top")
    return fig


def main():
    st.render(draw, NAME, INCLUDE_W, INCLUDE_W / 7.0, tight=False, extra=SI_RC)


if __name__ == "__main__":
    main()
