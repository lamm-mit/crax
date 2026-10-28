#!/usr/bin/env python3
"""SI Fig. S20, the test-day effect: (a) day 2 / day 1 ratio of the CRAX-WΩ direction means (dots) and of the lattice
day model (diamond, 95 % CI, P) for specific peak, elastic modulus, failure strain and specific work; (b) CRAX-WΩ elastic
modulus by test session; (c) tests per design and day.

Data: experiments/printed/results/statistics.json (test_day) and values.csv.
Output: out/si_fig20_test_day.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory

import printed_tests as E
import style as st

NAME = "si_fig20_test_day"
ORDER = ["crax_womega", "squashed_honeycomb", "regular_hexagon", "crax_mwomega", "crax_wu", "running_bond",
         "solid_vertical", "solid_flat"]


def draw():
    Z, INK, MUTE, RULE, NAVY = st.Z, st.INK, st.MUTE, st.RULE, st.NAVY
    fig = plt.figure(figsize=(6.5, 2.45))
    pa, pb, pc = [0.075, 0.2, 0.322, 0.7], [0.474, 0.2, 0.218, 0.7], [0.858, 0.2, 0.127, 0.7]
    TD = E.STATS["test_day"]
    LR, LM = TD["crax_womega_direction_day2_over_day1"], TD["lattice_model"]
    mets = [("spec_sigma", "specific\npeak"), ("k_20_60", "elastic\nmodulus"), ("eps_fail_pct", "fail.\nstrain"),
            ("spec_W", "specific\nwork")]
    rng = np.random.default_rng(7)
    a = fig.add_axes(pa)
    for i, (m, lb) in enumerate(mets):
        v = np.array(list(LR[m].values()))
        a.scatter(i - 0.1 + rng.uniform(-0.1, 0.1, v.size), v, s=9, color=E.PCOL["crax_womega"], alpha=0.85, lw=0, zorder=3)
        e = LM[m]
        a.errorbar(i + 0.18, e["day_ratio"], yerr=[[e["day_ratio"] - e["day_ci"][0]], [e["day_ci"][1] - e["day_ratio"]]],
                   fmt="D", ms=3.6, color=INK, mec="white", mew=0.4, capsize=1.6, elinewidth=0.9, zorder=4)
    a.axhline(1, color=MUTE, lw=0.6, zorder=0)
    a.set_xticks(range(len(mets)))
    a.set_xticklabels([f"{lb}\n×{LM[m]['day_ratio']:.2f}\n{E.ptxt(LM[m]['day_p'])}" for m, lb in mets], fontsize=Z.S,
                      linespacing=1.1)
    a.tick_params(axis="x", length=0)
    a.set_xlim(-0.5, len(mets) - 0.5)
    a.set_yscale("log")
    a.set_ylim(0.58, 1.8)
    a.yaxis.set_major_locator(FixedLocator([0.6, 0.8, 1.0, 1.2, 1.4, 1.6]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_locator(NullLocator())
    a.set_ylabel("day 2 / day 1")
    st.ax_letter(a, "a", dx=-0.2, dy=1.02)
    b = fig.add_axes(pb)
    sess = sorted({t["session"] for t in E.TESTS if t["design"] == "crax_womega"})
    lab_s = {}
    for day in ("20261008", "20261009"):
        for i_, s_ in enumerate([s for s in sess if s.startswith(day)]):
            lab_s[s_] = str(i_ + 1)
    for j, s in enumerate(sess):
        ts = [t for t in E.TESTS if t["design"] == "crax_womega" and t["session"] == s and t["use_work"]]
        for t in ts:
            E.rep_scatter(b, j + rng.uniform(-0.1, 0.1), t["E_app_MPa"], E.PCOL["crax_womega"], t, s=9,
                          marker="o" if s.startswith("20261008") else "^", alpha=0.9)
        med = float(np.median([t["E_app_MPa"] for t in ts]))
        b.plot([j - 0.22, j + 0.22], [med] * 2, color=INK, lw=1.0, zorder=5)
        b.text(j, 0.03, f"n {len(ts)}", ha="center", fontsize=Z.S, color=INK,
               transform=blended_transform_factory(b.transData, b.transAxes))
    b.set_xticks(range(len(sess)))
    b.set_xticklabels([lab_s[s] for s in sess], fontsize=Z.S)
    b.tick_params(axis="x", length=0)
    tr = blended_transform_factory(b.transData, b.transAxes)
    for day, lab_d in (("20261008", "day 1"), ("20261009", "day 2")):
        js = [j for j, s in enumerate(sess) if s.startswith(day)]
        b.text(np.mean(js), -0.10, lab_d, transform=tr, ha="center", va="top", fontsize=Z.S, color=INK)
    b.set_xlabel("test session", labelpad=12)
    b.set_ylim(0, max(t["E_app_MPa"] for t in E.TESTS if t["design"] == "crax_womega" and t["use_work"]) * 1.15)
    b.set_xlim(-0.6, len(sess) - 0.4)
    b.axvline(1.5, color=RULE, lw=0.8)
    b.set_ylabel(f"{st.label('crax_womega')} elastic modulus (MPa)")
    st.ax_letter(b, "b", dx=-0.32, dy=1.02)
    c = fig.add_axes(pc)
    TB = TD["tests_by_design_day"]
    for i, d in enumerate(ORDER):
        d1, d2 = TB[d]["day1"], TB[d]["day2"]
        c.barh(i, d1, color="#c9d1db", height=0.66, lw=0)
        c.barh(i, d2, left=d1, color=NAVY, height=0.66, lw=0)
        c.text(d1 + d2 + 0.7, i, f"{d1} + {d2}", ha="left", va="center", fontsize=Z.S, color=INK)
    c.set_yticks(range(len(ORDER)))
    c.set_yticklabels([E.PNAME[d] for d in ORDER], fontsize=Z.S)
    c.invert_yaxis()
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_xlim(0, 44)
    c.set_xticks([0, 10, 20, 30])
    c.set_xlabel("tests")
    c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#c9d1db", lw=0, label="day 1"),
                      plt.Rectangle((0, 0), 1, 1, color=NAVY, lw=0, label="day 2")],
             loc="lower right", fontsize=Z.S, handlelength=1.0, borderaxespad=0.1)
    st.ax_letter(c, "c", dx=-1.25, dy=1.02)
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.0, extra=E.SI_RC)


if __name__ == "__main__":
    main()
