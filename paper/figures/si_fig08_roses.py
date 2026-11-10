#!/usr/bin/env python3
"""SI Fig. S8, directional response: (a) 12-direction roses of the specific work (mean of 16 realizations +- s.e.,
mirrored to the full circle) of eight designs, (b) worst-direction against direction-mean work on the single cell and
on 4 x 4 and 8 x 8 supercells.

Data: data/directional/rose_rows.csv and rose_statistics.json (a and the single-cell points of b),
data/scale_transfer/supercell_rose_summary.csv (supercell points of b).
Output: out/si_fig08_roses.pdf / .png.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

import datasets as ds
import style as st

NAME = "si_fig08_roses"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
ROSE_ORDER = ["crax_womega", "crax_wu", "crax_wu_lv", "simp_komega", "running_bond", "squashed_honeycomb",
              "regular_hexagon", "voronoi_foam"]
SUPERCELL_DESIGNS = {"crax_womega", "crax_wu", "crax_wu_lv", "simp_ku", "simp_komega", "voronoi_foam",
                     "running_bond", "squashed_honeycomb", "regular_hexagon"}
NUM = {"a": {}, "b_single_cell": {}}


def draw():
    Z, INK, RULE = st.Z, st.INK, st.RULE
    J = ds.rose_statistics()
    ANG = np.array(ds.ROSE_ANGLES)
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.95], hspace=0.55, wspace=0.35)
    for j, k in enumerate(ROSE_ORDER):
        W, _ = ds.rose(k)
        d = J["designs"][k]
        assert np.allclose(W.mean(axis=1), d["angle_means"], rtol=0, atol=1e-15), k
        th = np.deg2rad(ANG)
        w = W.mean(axis=1) * 1e3
        e = W.std(axis=1, ddof=1) / np.sqrt(W.shape[1]) * 1e3
        th2, w2, e2 = np.r_[th, th + np.pi, th[0] + 2 * np.pi], np.r_[w, w, w[0]], np.r_[e, e, e[0]]
        ax = fig.add_subplot(gs[j // 4, j % 4], projection="polar")
        ax.fill_between(th2, w2 - e2, w2 + e2, color=st.color(k), alpha=0.25, lw=0)
        ax.plot(th2, w2, color=st.color(k), lw=1.3)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels(["0.5", "1.0"], fontsize=Z.S, color=INK)
        ax.set_xticks(np.deg2rad([0, 45, 90, 135]))
        ax.set_xticklabels(["0°", "45°", "90°", "135°"], fontsize=Z.S)
        ax.tick_params(pad=-1)
        ax.grid(color=RULE, lw=0.5)
        ax.spines["polar"].set_color(RULE)
        sw = w.max() / w.min()
        assert abs(sw - d["swing"]) < 1e-9, k
        ax.set_title(f"{st.label(k)}\nswing {sw:.2f}" + ("*" if k == "regular_hexagon" else ""), fontsize=Z.B, pad=6)
        NUM["a"][st.label(k)] = dict(mean_x1e3=[float(v) for v in w], se_x1e3=[float(v) for v in e], swing=float(sw))
        if j == 0:
            st.ax_letter(ax, "a", dx=-0.35, dy=1.12)
    with open(st.DATA / "scale_transfer" / "supercell_rose_summary.csv", newline="") as fh:
        summ = list(csv.DictReader(fh))
    hexr = {r["scale"].split()[0]: r for r in summ if r["design"] == "regular_hexagon" and "supercell" in r["scale"]}
    assert (hexr["4x4"]["work_mean_x1e3"], hexr["4x4"]["work_worst_x1e3"]) == ("0.4416", "0.2968"), hexr["4x4"]
    assert (hexr["8x8"]["work_mean_x1e3"], hexr["8x8"]["work_worst_x1e3"]) == ("0.3664", "0.2294"), hexr["8x8"]
    sc = [("1x1 single", "single cell (136 × 6, n = 16)"), ("4x4 supercell", "4 × 4 supercell (68 × 6, n = 4)"),
          ("8x8 supercell", "8 × 8 supercell (68 × 6, n = 4)")]
    used = {}
    for i, (tag, title) in enumerate(sc):
        ax = fig.add_subplot(gs[2, i])
        pts = []
        if tag == "1x1 single":
            for k in ROSE_ORDER + ["simp_ku"]:
                d = J["designs"][k]
                x, y = d["mean"] * 1e3, d["worst"] * 1e3
                ax.scatter(x, y, s=24, color=st.color(k), edgecolor="white", lw=0.4, zorder=3, marker="o")
                pts.append((x, y))
                used[k] = 1
                NUM["b_single_cell"][st.label(k)] = dict(mean_x1e3=x, worst_x1e3=y, worst_deg=d["worst_deg"])
        for r in ([] if tag == "1x1 single" else summ):
            k = r["design"]
            if not r["scale"].startswith(tag) or k not in SUPERCELL_DESIGNS:
                continue
            try:
                x, y = float(r["work_mean_x1e3"]), float(r["work_worst_x1e3"])
            except ValueError:
                continue
            ax.scatter(x, y, s=24, color=st.color(k), edgecolor="white", lw=0.4, zorder=3, marker="o")
            pts.append((x, y))
            used[k] = 1
        pts = np.array(pts)
        lo, hi = 0.0, pts.max() * 1.08
        ax.plot([lo, hi], [lo, hi], color=RULE, lw=0.7, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=Z.S)
        ax.set_xlabel("angle-mean work (×10$^{-3}$)", fontsize=Z.S)
        ax.tick_params(labelsize=Z.S)
        if i == 0:
            ax.set_ylabel("worst-direction work", fontsize=Z.S)
            st.ax_letter(ax, "b", dx=-0.38)
    lg = fig.add_subplot(gs[2, 3])
    lg.axis("off")
    for k in [k for k in ROSE_ORDER + ["simp_ku"] if k in used]:
        lg.scatter([], [], s=24, color=st.color(k), marker="o", label=st.label(k))
    lg.legend(frameon=False, fontsize=Z.S, loc="center left", labelspacing=0.35, handletextpad=0.2)
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, 1.074, extra=SI_RC)
    st.write_numbers(NAME, NUM)


if __name__ == "__main__":
    main()
