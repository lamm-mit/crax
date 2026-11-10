#!/usr/bin/env python3
"""SI Fig. S24, measured against predicted response of the printed specimens: (a) specific peak and (b) specific work,
measured / geometric mean of the lattices against the finite-dogbone prediction (printed-resin regime) normalized the
same way, with Spearman correlations; (c) normalized load-displacement curves, measured replicates and simulated
realizations.

Data: experiments/printed/results/statistics.json (measured_vs_predicted), values.csv and gauge_strain_curves.npz;
data/printed/simulated_dogbones.csv and data/printed/predictions/simulated_dogbone_curves.npz.
Output: out/si_fig24_predictions.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

import printed_tests as E
import style as st

NAME = "si_fig24_predictions"


def draw():
    Z, INK, MUTE, RULE = st.Z, st.INK, st.MUTE, st.RULE
    mvp = E.P["measured_vs_predicted"]
    rows = [dict(r, design=r["design"], angle=r["raster_angle"]) for r in mvp["rows"]]
    sp = mvp["spearman"]
    fig = plt.figure(figsize=(6.5, 5.55))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.45, 0.62], hspace=0.68, wspace=0.5, left=0.085, right=0.99,
                          top=0.86, bottom=0.08)
    for c, (mk, pk, title, key) in enumerate([("meas_spec_sigma", "pred_spec_P", "specific peak", "peak"),
                                              ("meas_spec_W", "pred_spec_W", "specific work", "work")]):
        ax = fig.add_subplot(gs[0, 3 * c:3 * c + 3])
        lat = [r for r in rows if r["design"] != "solid_vertical"]
        gm_m = np.exp(np.mean(np.log([r[mk] for r in lat])))
        gm_p = np.exp(np.mean(np.log([r[pk] for r in lat])))
        xs = np.array([r[pk] / gm_p for r in rows])
        ys = np.array([r[mk] / gm_m for r in rows])
        lim = (min(xs.min(), ys.min()) * (0.7 if key == "peak" else 0.55), max(xs.max(), ys.max()) * 1.3)
        ax.plot(lim, lim, color=RULE, lw=0.8, zorder=1)
        for r, x, y in zip(rows, xs, ys):
            ax.scatter(x, y, s=20, color=E.PCOL[r["design"]], edgecolor="white", lw=0.45, zorder=3)
        PH = lambda r: (r["angle"] - 90) % 180 if r["angle"] is not None else None
        # ("o", dx, dy, ha, two lines): offset in points; ("d", x, y, ha, two lines, relpos): text at data (x, y)
        # with a leader from the text's relpos corner
        LAB = {"peak": {("solid_vertical", None): ("o", -6, 4, "right", False),
                        ("crax_wu", 0): ("o", -6, 5, "right", False),
                        ("running_bond", 90): ("o", -5, 9, "right", True),
                        ("crax_mwomega", 0): ("o", 7, 3, "left", False),
                        ("crax_mwomega", 30): ("o", -6, 8, "right", True),
                        ("crax_mwomega", 150): ("o", 4, -11, "left", True),
                        ("squashed_honeycomb", 90): ("d", 0.44, 0.70, "left", True, (0.3, 1.0)),
                        ("crax_mwomega", 90): ("d", 1.55, 0.78, "left", False, (0.0, 0.5)),
                        ("crax_womega", 0): ("d", 1.55, 0.54, "left", False, (0.0, 0.5))},
               "work": {("solid_vertical", None): ("o", -6, 4, "right", False),
                        ("crax_wu", 0): ("o", -6, 6, "right", False),
                        ("running_bond", 90): ("o", 6, 5, "left", True),
                        ("crax_mwomega", 0): ("o", 7, -4, "left", False),
                        ("crax_mwomega", 30): ("d", 1.45, 0.95, "left", False, (0.0, 0.5)),
                        ("crax_mwomega", 90): ("d", 1.45, 0.83, "left", False, (0.0, 0.5)),
                        ("crax_mwomega", 150): ("d", 0.41, 0.60, "left", True, (0.6, 1.0)),
                        ("squashed_honeycomb", 90): ("d", 0.41, 1.42, "left", True, (0.3, 0.0)),
                        ("crax_womega", 0): ("d", 1.45, 0.635, "left", False, (0.0, 0.5))}}[key]
        WOMEGA_REST = {"peak": (1.55, 0.65), "work": (1.45, 0.725)}[key]
        for r, x, y in zip(rows, xs, ys):
            ph = PH(r) if r["design"] != "solid_vertical" else None
            if r["design"] == "crax_womega" and ph != 0:
                continue
            nm = "solid" if r["design"] == "solid_vertical" else E.PNAME[r["design"]]
            spec = LAB[(r["design"], ph)]
            lb = (nm if r["design"] == "solid_vertical"
                  else (f"{nm}\n$\\phi$ {ph}°" if spec[4] else f"{nm} $\\phi$ {ph}°"))
            if spec[0] == "o":
                ax.annotate(lb, (x, y), (spec[1], spec[2]), textcoords="offset points", fontsize=Z.S, color=INK,
                            ha=spec[3], va="center", zorder=4, linespacing=1.05)
            else:
                ax.annotate(lb, (x, y), (spec[1], spec[2]), textcoords="data", fontsize=Z.S, color=INK, ha=spec[3],
                            va="center", zorder=4, linespacing=1.05,
                            arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.5, shrinkA=1.0, shrinkB=2.5,
                                            relpos=spec[5]))
        womega5 = [(x, y) for r, x, y in zip(rows, xs, ys) if r["design"] == "crax_womega" and PH(r) != 0]
        cx, cy = max(p[0] for p in womega5), np.mean([p[1] for p in womega5])
        ax.annotate(f"{E.PNAME['crax_womega']} $\\phi$ 30–150°", (cx, cy), WOMEGA_REST, textcoords="data", fontsize=Z.S,
                    color=INK, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.5, shrinkA=1.0, shrinkB=2.5, relpos=(0.0, 0.5)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        tk = [t_ for t_ in (0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5) if lim[0] <= t_ <= lim[1]]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(tk))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_locator(NullLocator())
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=Z.S)
        ax.set_xlabel("predicted / geometric mean of lattices", fontsize=Z.S)
        ax.set_ylabel("measured / geometric mean of lattices", fontsize=Z.S)
        a1, a2, a3 = sp["all"][key], sp["lattices"][key], sp["crax_womega_directions"][key]
        ax.set_title(f"{title}: Spearman $\\rho$ {a1['rho']:.2f} (n = {a1['n']}, {E.ptxt(a1['p'])})\n"
                     f"lattices $\\rho$ {a2['rho']:.2f} ({E.ptxt(a2['p'])});\n"
                     f"{E.PNAME['crax_womega']} directions $\\rho$ {a3['rho']:.2f} (n = {a3['n']}, {E.ptxt(a3['p'])})",
                     loc="left", fontsize=Z.S, color=INK, linespacing=1.2)
        ax.set_aspect("equal", adjustable="box")
        st.ax_letter(ax, "ab"[c], dx=-0.2, dy=1.22)
    hs = [Line2D([], [], ls="", marker="o", ms=4.0, color=E.PCOL[d], mec="white", label=E.PNAME[d])
          for d in ("crax_womega", "crax_wu", "crax_mwomega", "squashed_honeycomb", "running_bond", "solid_vertical")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.53, 1.035), ncol=6, fontsize=Z.S,
               handletextpad=0.1, columnspacing=0.8)
    panels = [("crax_womega", 90, f"{E.PNAME['crax_womega']}\n$\\phi$ 0°"),
              ("crax_wu", 90, f"{E.PNAME['crax_wu']}\n$\\phi$ 0°"),
              ("crax_mwomega", 90, f"{E.PNAME['crax_mwomega']}\n$\\phi$ 0°"),
              ("squashed_honeycomb", 0, "squashed\nhoneycomb $\\phi$ 90°"),
              ("running_bond", 0, f"{E.PNAME['running_bond']}\n$\\phi$ 90°"), ("solid_vertical", 0, "solid,\nvertical")]
    for k, (d, ang, ttl) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        cc = E.PCOL[d]
        for t in [t for t in E.TESTS if t["design"] == d and t["angle"] == ang and t["use_work"]]:
            u, F = E.trim(*E.curve(t["test"]))
            ip = int(np.argmax(F))
            ax.plot(u / u[ip], F / F[ip], color=cc, lw=0.9, alpha=0.9, ls="-")
        for (us, Rs, Ppk, upk) in E.sim_curves(d, ang):
            ax.plot(us / upk, Rs / Ppk, color=INK, lw=0.7, ls=(0, (3, 1.5)), alpha=0.8)
        ax.set_xlim(0, 2.5)
        ax.set_ylim(0, 1.25)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(ttl, fontsize=Z.S, loc="left", color=INK, pad=2, linespacing=1.05)
        ax.set_xlabel("u / u$_{peak}$", fontsize=Z.S, labelpad=1)
        ax.tick_params(labelsize=Z.S)
        if k == 0:
            ax.set_ylabel("F / F$_{peak}$", fontsize=Z.S)
            st.ax_letter(ax, "c", dx=-0.75, dy=1.12)
        else:
            ax.set_yticklabels([])
    y1 = ax.get_position().y1
    lh = [Line2D([], [], color=E.SOFT, lw=0.9, label="measured replicate"),
          Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 1.5)), label="simulated field (resin regime)")]
    fig.legend(handles=lh, loc="lower left", bbox_to_anchor=(0.2, y1 + 0.075), ncol=2, fontsize=Z.S,
               handlelength=2.4, columnspacing=1.6)
    return fig


def main():
    st.render(draw, NAME, 0.84 * st.SI_TEXTWIDTH, 0.843, extra=E.SI_RC)


if __name__ == "__main__":
    main()
