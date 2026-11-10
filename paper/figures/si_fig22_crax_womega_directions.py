#!/usr/bin/env python3
"""SI Fig. S22, the printed CRAX-WΩ by load direction: (a, b) specific peak stress and specific work of every replicate
on a half rose, direction means (band: pooled-t 95 % CI) and the simulated rose shape rescaled to the measured mean;
(c, d) the same normalized by the rose mean, raw and day-adjusted, with the direction-dependence statistics.

Data: experiments/printed/results/statistics.json (profiles, rose shape of the simulation) and values.csv.
Output: out/si_fig22_crax_womega_directions.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import printed_tests as E
import style as st

NAME = "si_fig22_crax_womega_directions"


def draw():
    Z, INK, MUTE, RULE = st.Z, st.INK, st.MUTE, st.RULE
    womega = [t for t in E.TESTS if t["design"] == "crax_womega"]
    shape = {r["raster_angle"]: r for r in E.P["measured_vs_predicted"]["crax_womega_rose_shape"]}
    DY = 0.45
    W, H = 6.5, 5.3 + DY
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h, **kw: fig.add_axes([x / W, y / H, w / W, h / H], **kw)
    rng = np.random.default_rng(3)
    WC = WI = E.PCOL["crax_womega"]
    MK = {"D1": "o", "D2": "^"}
    for c, (m, usek, rel_m, rel_p, title, unit, rt, ylab) in enumerate([
            ("spec_sigma", "use_peak", "meas_sigma_rel", "pred_P_rel", "specific peak stress", "kN m kg$^{-1}$",
             [5, 10, 15], "specific peak stress / rose mean"),
            ("spec_W", "use_work", "meas_W_rel", "pred_W_rel", "specific work to failure", "J kg$^{-1}$",
             [250, 500, 750], "specific work / rose mean")]):
        pr = E.profile(m, "crax_womega")
        prof, adj, lgd = pr["raw"], pr["day_adjusted"], pr["direction_given_day"]
        labs = prof["raster_angles"]
        phis = np.array([(L - 90) % 180 for L in labs])
        o = np.argsort(phis)
        phis = phis[o]
        mu = np.array(prof["means"])[o]
        lo = np.array([v[0] for v in prof["ci95_pooled_t"]])[o]
        hi = np.array([v[1] for v in prof["ci95_pooled_t"]])[o]
        nlab = np.array(prof["n_per_direction"])[o]
        amu = np.array(adj["means"])[o]
        rose, arose = mu.mean(), amu.mean()
        sl = sorted(shape, key=lambda L: (L - 90) % 180)
        sphi = np.array([(L - 90) % 180 for L in sl])
        meas6 = np.mean([mu[list(phis).index((L - 90) % 180)] for L in sl])
        sim_abs = np.array([shape[L][rel_p] for L in sl]) * meas6
        x0 = 0.40 + 3.13 * c
        xc = x0 + 1.42
        R, yd = 1.22, 3.52 + DY
        ax = box(xc - R, yd - R / 2, 2 * R, 2 * R, projection="polar")
        ax.set_in_layout(False)
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        th = np.deg2rad(np.r_[phis, 180])
        cl = lambda v: np.r_[v, v[0]]
        ax.fill_between(th, cl(lo), cl(hi), color=WC, alpha=0.20, lw=0, zorder=2)
        ax.plot(th, cl(mu), color=WC, lw=1.4, zorder=4)
        for t in womega:
            dphi = rng.uniform(2.0, 4.5) if t["phi"] == 0 else rng.uniform(-1.6, 1.6)
            x = np.deg2rad(t["phi"] + dphi)
            E.rep_scatter(ax, x, t[m], WI, t, s=10, z=7 if t["two_load"] else 5, marker=MK[t["day"]],
                          notused=not t[usek], clip=False)
        ax.plot(np.deg2rad(np.r_[sphi, 180]), cl(sim_abs), color=INK, lw=0.9, ls=(0, (3.5, 1.8)), zorder=6)
        ax.scatter(np.deg2rad(sphi), sim_abs, marker="s", s=9, color=INK, zorder=6, lw=0)
        rmax = max(max(t[m] for t in womega), sim_abs.max()) * 1.06
        ax.set_ylim(0, rmax)
        ax.set_yticks(rt)
        ax.set_yticklabels([f"{v:g}" for v in rt], fontsize=Z.S, color=INK)
        ax.set_rlabel_position(-4)
        ax.set_xticks(np.deg2rad(range(0, 181, 30)))
        ax.set_xticklabels([f"{a}°" for a in range(0, 181, 30)], fontsize=Z.S)
        ax.tick_params(pad=0)
        ax.grid(color=RULE, lw=0.5)
        ax.spines["polar"].set_color(RULE)
        fig.text(xc / W, (5.22 + DY) / H, f"{title} ({unit})", fontsize=Z.B, color=INK, ha="center", va="top")
        fig.text((xc - 0.58) / W, (yd - 0.07) / H, "angle: load direction $\\phi$", fontsize=Z.S, color=INK,
                 ha="center", va="top")
        fig.text((x0 - 0.38) / W, (5.3 + DY) / H, "ab"[c], fontsize=Z.L, fontweight="bold", color=INK, va="top")
        bx = box(x0 + 0.14, 0.98 + 0.20, 2.58, 1.55)
        bx.fill_between(phis, lo / rose, hi / rose, color=WC, alpha=0.18, lw=0, zorder=1)
        bx.plot(phis, mu / rose, color=WC, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.4, zorder=4)
        bx.plot(phis, amu / arose, color=WI, lw=0.8, marker="o", ms=3.4, mfc="white", mec=WI, mew=0.8, zorder=5)
        bx.plot(sphi, sim_abs / rose, color=INK, lw=0.9, ls=(0, (3.5, 1.8)), marker="s", ms=2.8, mew=0, zorder=6)
        bx.axhline(1.0, color=MUTE, lw=0.6, zorder=0)
        ylo, yhi, yt = ((0.62, 1.32, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]) if m == "spec_sigma"
                        else (0.4, 1.46, [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]))
        bx.set_ylim(ylo, yhi + 0.12 * (yhi - ylo))
        bx.set_yticks(yt)
        bx.set_xlim(-6, 171)
        bx.set_xticks(range(0, 181, 30))
        bx.set_xticklabels([f"{a}°" for a in range(0, 181, 30)])
        yn = yhi + 0.065 * (yhi - ylo)
        for p_, n_ in zip(phis, nlab):          # directions with n = 2 in the design colour
            bx.text(p_, yn, f"{n_}", ha="center", va="center", fontsize=Z.S, color=WC if n_ < 3 else INK,
                    fontweight="bold" if n_ < 3 else "normal")
        bx.text(-9, yn, "n", ha="right", va="center", fontsize=Z.S, color=INK)
        bx.set_xlabel("load direction $\\phi$")
        bx.set_ylabel(ylab)
        s = (f"raw: max/min {prof['swing_max_over_min']:.2f} (permutation {E.ptxt(prof['swing_perm_p'])});\n"
             f"ANOVA {E.ptxt(prof['p_F'])}; CV {100 * prof['cv_corrected']:.1f} %\n"
             f"day-adjusted: max/min {adj['swing_max_over_min']:.2f} (perm. {E.ptxt(adj['swing_perm_p'])});\n"
             f"ANOVA {E.ptxt(adj['p_F'])}; CV {100 * adj['cv_corrected']:.1f} %\n"
             f"direction effect given test day: {E.ptxt(lgd['p'])}")
        fig.text((x0 + 0.14) / W, (2.6 + 0.24) / H, s, fontsize=Z.S, color=INK, ha="left", va="bottom",
                 linespacing=1.25)
        fig.text((x0 - 0.38) / W, (3.05 + 0.62) / H, "cd"[c], fontsize=Z.L, fontweight="bold", color=INK, va="top")
    h = [Line2D([], [], color=WC, lw=1.4, marker="o", ms=3.6, mec="white",
                label="direction mean, raw (band: pooled-t 95 % CI)"),
         Line2D([], [], color=WI, lw=0.8, marker="o", ms=3.6, mfc="white", mec=WI,
                label="direction mean, day-adjusted"),
         Line2D([], [], color=INK, lw=0.9, ls=(0, (3.5, 1.8)), marker="s", ms=3.0, mew=0,
                label="simulation, rescaled (shape only)"),
         Line2D([], [], ls="", marker="o", ms=4.2, color=WI, mec="white", label="replicate, day 1"),
         Line2D([], [], ls="", marker="^", ms=4.4, color=WI, mec="white", label="replicate, day 2"),
         Line2D([], [], ls="", marker="^", ms=4.6, mfc="white", mec=WI, mew=0.8,
                label="two load histories (early grip slip): video values")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=Z.S, bbox_to_anchor=(0.5, 0.0), handlelength=2.2,
               columnspacing=1.2, handletextpad=0.5, labelspacing=0.35)
    return fig


def main():
    st.render(draw, NAME, 0.84 * st.SI_TEXTWIDTH, 0.852, extra=E.SI_RC)


if __name__ == "__main__":
    main()
