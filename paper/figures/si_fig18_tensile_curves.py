#!/usr/bin/env python3
"""SI Fig. S18, every tensile test of record: nominal stress against video gauge strain, one panel per design and
direction group, (a) CRAX-WΩ in 12 directions, (b) the other lattices, (c) the vertical and flat solids.

Data: experiments/printed/results/values.csv and gauge_strain_curves.npz, data/printed/tests.csv; see printed_tests.py.
Output: out/si_fig18_tensile_curves.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import printed_tests as E
import style as st

NAME = "si_fig18_tensile_curves"


def tints(c, n, top=0.62):
    """the design colour and n-1 lighter tints of it (never darker)"""
    return [c] + [st.mix(c, "#ffffff", top * k / max(n - 1, 1)) for k in range(1, n)]


SHADES = {"crax_womega": tints(E.PCOL["crax_womega"], 3, 0.55), "crax_wu": [E.PCOL["crax_wu"]],
          "running_bond": [E.PCOL["running_bond"]], "crax_mwomega": tints(E.PCOL["crax_mwomega"], 4, 0.68),
          "squashed_honeycomb": tints(E.PCOL["squashed_honeycomb"], 4, 0.62),
          "regular_hexagon": tints(E.PCOL["regular_hexagon"], 3, 0.55), "solid_vertical": [E.PCOL["solid_vertical"]],
          "solid_flat": [E.PCOL["solid_flat"]]}


def draw():
    Z, INK = st.Z, st.INK
    fig = plt.figure(figsize=(6.5, 6.3))
    gs = fig.add_gridspec(3, 4, hspace=0.44, wspace=0.13, left=0.075, right=0.995, top=0.95, bottom=0.075)
    panels = [("crax_womega", [0, 15, 30]), ("crax_womega", [45, 60, 75]), ("crax_womega", [90, 105, 120]),
              ("crax_womega", [135, 150, 165]), ("crax_wu", [0]), ("crax_mwomega", [0, 30, 90, 150]),
              ("squashed_honeycomb", [0, 150, 120, 90]), ("regular_hexagon", [120, 105, 90]),
              ("running_bond", [90]), ("solid_vertical", [None]), ("solid_flat", [None])]
    first_lat = None
    for k, (d, phis) in enumerate(panels):
        r_, c_ = divmod(k, 4)
        solid = d in ("solid_vertical", "solid_flat")
        ax = fig.add_subplot(gs[r_, c_], sharex=None if solid or first_lat is None else first_lat,
                             sharey=None if solid or first_lat is None else first_lat)
        if solid:
            bb = ax.get_position()
            sh = 0.075 if d == "solid_vertical" else 0.045
            ax.set_position([bb.x0 + sh, bb.y0, bb.width - 0.045, bb.height])
        if not solid and first_lat is None:
            first_lat = ax
        handles = []
        for j, ph in enumerate(phis):
            c = SHADES[d][j]
            ts = sorted([t for t in E.TESTS if t["design"] == d and t["phi"] == ph], key=lambda t: t["rep"])
            for t in ts:
                u, F = E.trim(*E.curve(t["test"]))
                x, y = 100 * u / E.L_GRIP, F / E.A0
                # after the peak the curve is drawn at the largest strain reached (where the crack ran outside the
                # tracked window the gauge strain falls back as the load drops); data unchanged
                ip_ = int(np.argmax(y))
                x = x.copy()
                x[ip_:] = np.maximum.accumulate(x[ip_:])
                ax.plot(x, y, color=c, lw=0.85, ls="-", zorder=3, alpha=0.95, solid_capstyle="round")
                i = int(np.argmax(y))
                E.peak_marker(ax, x[i], y[i], c, t)
                if not t["use_work"]:
                    ax.annotate("peak only", (x[i], y[i]), (8, 5), textcoords="offset points", fontsize=Z.S,
                                color=INK, ha="right", va="bottom")
            if not solid:
                handles.append(Line2D([], [], color=c, lw=1.4, label=f"$\\phi$ {E.phi_lab(d, ph)}  (n = {len(ts)})"))
        if d == "crax_womega":
            ttl = f"{E.PNAME[d]}, $\\phi$ {phis[0]}–{phis[-1]}°"
        elif solid:
            ttl = f"{E.PNAME[d]}  (n = {len([t for t in E.TESTS if t['design'] == d])})"
        else:
            ttl = E.PNAME[d]
        ax.set_title(ttl, loc="left", fontsize=Z.B, color=INK, pad=3)
        if handles:
            ax.legend(handles=handles, loc="upper left", fontsize=Z.S, handlelength=1.1, handletextpad=0.4,
                      labelspacing=0.18, borderaxespad=0.1)
        if solid:
            ax.set_ylim(0, 56)
            ax.set_xlim(0, 7.6 if d == "solid_vertical" else 2.2)
            ax.set_yticks([0, 20, 40])
            if d == "solid_vertical":
                ax.set_ylabel("nominal stress (MPa)")
        else:
            ax.set_xlim(0, 5.0)
            ax.set_ylim(0, 15.5)
            ax.set_yticks([0, 4, 8, 12])
            ax.set_xticks([0, 1, 2, 3, 4, 5])
            if c_ != 0:
                plt.setp(ax.get_yticklabels(), visible=False)
            else:
                ax.set_ylabel("nominal stress (MPa)")
        if r_ == 2 or (r_ == 1 and c_ == 3):
            ax.set_xlabel("gauge strain (%)")
        if k == 0:
            st.ax_letter(ax, "a", dx=-0.3, dy=1.03)
        if d == "crax_wu":
            st.ax_letter(ax, "b", dx=-0.3, dy=1.03)
        if d == "solid_vertical":
            st.ax_letter(ax, "c", dx=-0.36, dy=1.03)
    kx = fig.add_subplot(gs[2, 3])
    kx.axis("off")
    bb = kx.get_position()
    kx.set_position([bb.x0 + 0.03, bb.y0, bb.width - 0.03, bb.height])
    kh = [Line2D([], [], color=E.SOFT, lw=0.9, marker="o", ms=2.8, mfc=E.SOFT, mec="white", mew=0.3,
                 label="test (dot: peak force)"),
          Line2D([], [], color=E.SOFT, lw=0.9, marker="o", ms=3.7, mfc="white", mec=E.SOFT, mew=0.9,
                 label="two load histories\n(early grip slip):\nvideo values")]
    kx.legend(handles=kh, loc="upper left", fontsize=Z.S, handlelength=2.2, labelspacing=0.9, borderaxespad=0.0,
              bbox_to_anchor=(0.0, 1.02))
    kx.text(0.0, 0.0, "Lattice panels share\naxes; all strains are\nvideo gauge strains\n(Methods).",
            transform=kx.transAxes, fontsize=Z.S, color=INK, va="bottom", linespacing=1.25)
    return fig


def main():
    st.render(draw, NAME, 0.86 * st.SI_TEXTWIDTH, 0.86, extra=E.SI_RC)


if __name__ == "__main__":
    main()
