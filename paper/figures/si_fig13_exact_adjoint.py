#!/usr/bin/env python3
"""SI Fig. S13, CRAX-WΩ re-optimized with the exact adjoint: (a) the two cells (2 x 2 tiles) and their overlap,
(b) specific work against load direction (12 directions x 16 shared realizations, 95 % t band, weakest direction),
(c) CVaR_alpha of specific work over all 192 simulations against the tail fraction.

Data: designs/crax_womega/unbinarized_physical_density.npy, designs/crax_womega_exact_adjoint/
unbinarized_physical_density.npy (final physical densities, cut at 0.5), data/directional/rose_rows.csv and
rose_statistics.json.
Output: out/si_fig13_exact_adjoint.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as sst

import datasets as ds
import style as st

NAME = "si_fig13_exact_adjoint"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
OTHER = st.MUTE                                    # designs without a palette colour


def draw():
    Z, INK, MUTE, RULE = st.Z, st.INK, st.MUTE, st.RULE
    womega = np.load(st.DESIGNS / "crax_womega" / "unbinarized_physical_density.npy")
    pa = np.load(st.DESIGNS / "crax_womega_exact_adjoint" / "unbinarized_physical_density.npy")
    bw, bp = womega > 0.5, pa > 0.5
    iou = (bw & bp).sum() / (bw | bp).sum()
    best = max(((np.roll(np.roll(bp, dy, 0), dx, 1) & bw).sum() / (np.roll(np.roll(bp, dy, 0), dx, 1) | bw).sum())
               for dy in range(100) for dx in range(100))
    J = ds.rose_statistics()
    Wa, _ = ds.rose("crax_womega")
    Wb, _ = ds.rose("crax_womega_exact_adjoint")
    da, db = J["designs"]["crax_womega"], J["designs"]["crax_womega_exact_adjoint"]
    for W_, d_ in ((Wa, da), (Wb, db)):
        assert np.allclose(W_.mean(axis=1), d_["angle_means"], rtol=0, atol=1e-15)
    ANG = np.array(ds.ROSE_ANGLES)
    fig = plt.figure(figsize=(7.0, 2.5))
    pos = {"a1": [0.01, 0.22, 0.17, 0.48], "a2": [0.20, 0.22, 0.17, 0.48], "b": [0.47, 0.20, 0.25, 0.68],
           "c": [0.80, 0.20, 0.185, 0.68]}
    for j, (img, t) in enumerate(((womega, f"{st.label('crax_womega')}\n(optimization gradient)"),
                                  (pa, "re-optimized\n(exact adjoint)"))):
        ax = fig.add_axes(pos[("a1", "a2")[j]])
        st.imshow_hi(ax, np.tile(img > 0.5, (2, 2)), origin="upper", cmap=st.DESIGN, vmin=0, vmax=1.3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(t, fontsize=Z.S, color=INK)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(RULE)
        if j == 0:
            st.ax_letter(ax, "a", dx=-0.05, dy=1.25)
    fig.text(0.19, 0.08, f"IoU {iou:.2f} ({best:.2f} at best periodic shift)", fontsize=Z.S, color=INK, ha="center")
    c = fig.add_axes(pos["b"])
    ang = np.r_[ANG, 180]
    t975 = sst.t.ppf(0.975, Wa.shape[1] - 1)
    for W_, d_, cc, lb in ((Wa, da, st.color("crax_womega"), st.label("crax_womega")),
                           (Wb, db, OTHER, "exact adjoint")):
        m = W_.mean(axis=1) * 1e3
        h = t975 * W_.std(axis=1, ddof=1) / np.sqrt(W_.shape[1]) * 1e3
        m2, h2 = np.r_[m, m[0]], np.r_[h, h[0]]
        c.fill_between(ang, m2 - h2, m2 + h2, color=cc, alpha=0.18, lw=0)
        c.plot(ang, m2, color=cc, lw=1.2, marker="o", ms=2.6, mec="white", mew=0.3,
               label=f"{lb}:\nmax/min {d_['swing']:.2f}, CV {d_['cv']:.2f}")
        iw = int(np.argmin(m))
        c.scatter(ANG[iw], m[iw], s=20, marker="D", facecolor="white", edgecolor=cc, lw=0.9, zorder=5)
    c.set_xlim(-8, 188)
    c.set_xticks([0, 30, 60, 90, 120, 150, 180])
    c.set_xticklabels(["0", "", "60", "", "120", "", "180"])
    c.set_ylim(0, 1.1)
    c.set_yticks([0, 0.5, 1.0])
    c.set_xlabel("load direction $\\phi$ (°)")
    c.set_ylabel("specific work (×10$^{-3}$)")
    c.legend(frameon=False, fontsize=Z.S, loc="lower left", handlelength=1.4, borderaxespad=0.2)
    st.ax_letter(c, "b", dx=-0.24)
    d = fig.add_axes(pos["c"])
    fr = np.linspace(0.05, 1.0, 40)
    cv = lambda v, f: np.sort(np.ravel(v))[:max(1, int(np.ceil(f * v.size)))].mean()
    d.plot(fr, [cv(Wa, f) * 1e3 for f in fr], color=st.color("crax_womega"), lw=1.3, label=st.label("crax_womega"))
    d.plot(fr, [cv(Wb, f) * 1e3 for f in fr], color=OTHER, lw=1.3, label="exact adjoint")
    d.axvline(0.25, color=MUTE, lw=0.6, ls=":")
    d.axvline(0.5, color=MUTE, lw=0.6, ls=":")
    d.set_xlabel("tail fraction $\\alpha$")
    d.set_ylabel("CVaR$_\\alpha$ of specific work (×10$^{-3}$)", fontsize=Z.S)
    d.legend(frameon=False, fontsize=Z.S, loc="lower right")
    st.ax_letter(d, "c", dx=-0.42)
    assert abs(cv(Wa, 0.5) - da["cvar50_all"]) < 1e-15 and abs(cv(Wb, 0.5) - db["cvar50_all"]) < 1e-15
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 0.93, extra=SI_RC)


if __name__ == "__main__":
    main()
