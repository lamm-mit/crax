#!/usr/bin/env python3
"""SI Fig. S10, single-member knockouts: (a) the twelve knockout sites of each design colored by the site
robustness r = peak (defected) / peak (intact), (b) mean against between-site s.d. of r, (c) every site's r.

Data: designs/<key>/design.npy, data/knockouts/knockout_sites.csv, data/knockouts/knockout_summary.json.
Output: out/si_fig10_knockouts.pdf / .png.
"""
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import style as st

NAME = "si_fig10_knockouts"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
ORDER = ["simp_ku", "crax_wu_lv", "simp_komega", "voronoi_foam", "crax_wu", "squashed_honeycomb", "running_bond"]
# CRAX-WΩ is not drawn: its knockouts were loaded along x only (it is compared on the 12-direction rose only)


def draw():
    Z, INK, MUTE, RULE, GREY_D = st.Z, st.INK, st.MUTE, st.RULE, st.GREY_D
    with open(st.DATA / "knockouts" / "knockout_sites.csv", newline="") as fh:
        sites = list(csv.DictReader(fh))
    summary = json.loads((st.DATA / "knockouts" / "knockout_summary.json").read_text())
    fig = plt.figure(figsize=(7.0, 3.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.05], hspace=0.38)
    top = gs[0].subgridspec(1, len(ORDER), wspace=0.08)
    norm = Normalize(0.45, 1.0)
    cm = plt.get_cmap("magma")
    S = {}
    for j, k in enumerate(ORDER):
        d = S[k] = summary[k]
        rho = np.load(st.DESIGNS / k / "design.npy").astype(float)
        ax = fig.add_subplot(top[j])
        st.imshow_hi(ax, rho > 0.5, origin="upper", cmap=st.DESIGN, vmin=0, vmax=1.6)
        for r in sites:
            if r["design"] != k:
                continue
            rv = d["per_site_r"][r["site"]]
            ax.scatter(int(r["site_x"]), int(r["site_y"]), s=16, color=cm(norm(rv)), edgecolor="white", lw=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(st.label(k).replace("squashed ", "squashed\n"), fontsize=Z.S, pad=2, color=INK, va="bottom")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(RULE)
        if j == 0:
            st.ax_letter(ax, "a", dx=-0.3, dy=1.2)
    cax = fig.add_axes([0.915, 0.665, 0.01, 0.2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax)
    cb.ax.tick_params(labelsize=Z.S)
    cb.set_label("site $r$", fontsize=Z.S)
    cb.outline.set_visible(False)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1, 1.5], wspace=0.42)
    a, b = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
    off = {"simp_komega": ((-8, 7), "left"), "crax_wu": ((-4, -3), "right"), "crax_wu_lv": ((-4, -8), "right"),
           "simp_ku": ((-4, -3), "right")}
    for i, k in enumerate(ORDER):
        r = np.array(list(S[k]["per_site_r"].values()))
        a.scatter(r.mean(), r.std(), s=30, color=st.color(k), edgecolor="white", lw=0.5, zorder=3)
        xy, ha = off.get(k, ((4, 3), "left"))
        a.annotate(st.label(k), (r.mean(), r.std()), textcoords="offset points", xytext=xy, fontsize=Z.S, color=INK,
                   ha=ha)
        b.scatter(r, np.full_like(r, i) + np.random.default_rng(i).uniform(-0.18, 0.18, r.size), s=9,
                  color=st.color(k), edgecolor="none", alpha=0.9)
        b.plot([r.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.0)
    a.set_xlabel("mean site $r$")
    a.set_ylabel("between-site s.d. of $r$")
    st.ax_letter(a, "b", dx=-0.25)
    b.axvline(0.8, color=GREY_D, lw=0.7, ls=":")
    b.text(0.795, -0.55, "fragile < 0.8", fontsize=Z.S, color=INK, ha="right")
    b.axvline(1.0, color=MUTE, lw=0.7, ls="--")
    b.set_yticks(range(len(ORDER)))
    b.set_yticklabels([st.label(k) for k in ORDER], fontsize=Z.S)
    b.invert_yaxis()
    b.set_xlabel("per-site $r$ = peak (defected) / peak (intact)")
    st.ax_letter(b, "c", dx=-0.32)
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.0, extra=SI_RC)


if __name__ == "__main__":
    main()
