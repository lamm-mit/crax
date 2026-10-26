#!/usr/bin/env python3
"""SI Fig. S2, discretization bias of the evaluation protocol: (a) work error of the unbinarized CRAX-WU-LV and
SIMP-KU-LV against the 272 x 6 anchor as a function of the solves per load window (steps x sweeps), (b) the CRAX / SIMP
work ratio, (c) the paired work advantage of CRAX-WU-LV over SIMP-KU-LV (48 realizations) along the protocol ladder.

Data: data/protocol/factorial_rows.csv (a, b: resolution 100, 8 paired realizations per protocol),
data/protocol/paired_advantage.csv (c: relative improvement, drawn at the 0.1 % resolution of the published table).
Output: out/si_fig02_ladder.pdf / .png.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

import style as st

NAME = "si_fig02_ladder"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def factorial():
    """mean work per protocol tag 'steps x sweeps' and design"""
    D = {}
    for r in read_csv(st.DATA / "protocol" / "factorial_rows.csv"):
        D.setdefault(f"{r['steps']}x{r['sweeps']}", {}).setdefault(r["design"], []).append(float(r["work"]))
    return {t: {k: np.mean(v) for k, v in d.items()} for t, d in D.items()}


def ladder():
    """[(tag, paired work advantage in %, rounded to 0.1)] in the order of the table"""
    return [(f"{r['steps']}x{r['sweeps']}", round(100 * float(r["relative_improvement"]), 1))
            for r in read_csv(st.DATA / "protocol" / "paired_advantage.csv")]


def draw():
    Z, INK, MUTE = st.Z, st.INK, st.MUTE
    D = factorial()
    anc = D["272x6"]
    fig, (a, a2, b) = plt.subplots(1, 3, figsize=(7.0, 2.5),
                                   gridspec_kw={"wspace": 0.5, "width_ratios": [1, 0.8, 1.15]})
    tags = sorted(D, key=lambda t: int(t.split("x")[0]) * int(t.split("x")[1]))
    nsol = np.array([int(t.split("x")[0]) * int(t.split("x")[1]) for t in tags])
    for k, nm in (("crax_wu_lv", f"{st.label('crax_wu_lv')} (grey)"), ("simp_ku_lv", f"{st.label('simp_ku_lv')} (grey)")):
        err = np.array([(D[t][k] / anc[k] - 1) * 100 for t in tags])
        a.plot(nsol, err, "o", ms=4, color=st.color(k), mec="white", mew=0.4, label=nm)
    for t, x in zip(tags, nsol):
        if t in ("20x2", "136x6", "136x1", "20x6"):
            y = (D[t]["simp_ku_lv"] / anc["simp_ku_lv"] - 1) * 100
            a.annotate(t.replace("x", "×"), (x, y), textcoords="offset points", xytext=(4, 2), fontsize=Z.S, color=INK)
    a.axhline(0, color=MUTE, lw=0.6)
    a.set_xscale("log")
    a.set_xlabel("solves per window (steps × sweeps)")
    a.set_ylabel("work error vs 272 × 6 (%)")
    a.legend(frameon=False, fontsize=Z.S, loc="upper right")
    ratio = np.array([D[t]["crax_wu_lv"] / D[t]["simp_ku_lv"] for t in tags])
    a2.plot(nsol, ratio, "o-", ms=3.5, lw=0.9, color=st.color("crax_wu_lv"), mec="white", mew=0.4)
    a2.axhline(1, color=MUTE, lw=0.6)
    a2.set_xscale("log")
    a2.set_xlabel("solves per window")
    a2.set_ylabel("work ratio, CRAX / SIMP")
    a2.annotate("optimization\n20 × 2", (40, ratio[0]), textcoords="offset points", xytext=(6, -4), fontsize=Z.S,
                color=INK)
    st.ax_letter(a, "a", dx=-0.3)
    st.ax_letter(a2, "b", dx=-0.42)
    L = ladder()
    cost = np.array([int(r.split("x")[0]) * int(r.split("x")[1]) for r, _ in L])
    v = np.array([x for _, x in L])
    sweeps = np.array([int(r.split("x")[1]) for r, _ in L])
    for sw, mk in ((2, "o"), (6, "s"), (12, "D"), (24, "^")):      # marker = sweeps per step (not a design)
        m = sweeps == sw
        b.plot(cost[m], v[m], marker=mk, ls="-", color=st.color("crax_wu_lv"), ms=4.5, lw=0.9, mec="white",
               mew=0.5, label=f"{sw} sweeps / step")
    i = [r for r, _ in L].index("136x6")
    b.scatter([cost[i]], [v[i]], s=80, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)
    b.annotate("136 × 6", (cost[i], v[i]), textcoords="offset points", xytext=(-8, -16), fontsize=Z.S, color=INK)
    b.axhline(0, color=MUTE, lw=0.6)
    b.set_xscale("log")
    b.set_ylim(-12, 40)
    b.set_xlabel("solves per window")
    b.set_ylabel("paired work advantage (%)")
    b.legend(frameon=False, fontsize=Z.S, loc="lower right")
    st.ax_letter(b, "c", dx=-0.3)
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.09, extra=SI_RC)


if __name__ == "__main__":
    main()
