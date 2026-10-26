#!/usr/bin/env python3
"""SI Fig. S15, structures of the morphology study: the seven canonical motifs and four of the 40 random structures of
each family (solid fraction 0.350), spanning each family's generator parameter; 2 x 2 tiles.

Data: analysis/morphology/results/library.csv and library.npz.
Output: out/si_fig15_structure_library.pdf / .png.
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import morphology as M
import style as st

NAME = "si_fig15_structure_library"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
BOARD_INK = "#0b1626"                              # cell ink of the library sheet


def two_lines(s):
    for a, b in ((", ", ",\n"), (" + ", " +\n"), ("corr. length ", "corr. length\n")):
        if a in s:
            return s.replace(a, b, 1)
    return s


def picks(ids, prm, f):
    """four members per family across its generator parameter (Lloyd iterations 0 / 2 / 8 / 32 for the Voronoi
    foams; quantiles 0, 1/3, 2/3, 1 of the parameter otherwise)"""
    m = [i for i in ids if i.startswith(f + "_")]
    if f == "lloyd_voronoi":
        out = []
        for lv in (0, 2, 8, 32):
            c = [i for i in m if prm[i]["lloyd"] == lv]
            if c:
                out.append((c[0], f"Lloyd {lv}, {prm[c[0]]['seeds']} seeds"))
        return out
    key = {"bimodal_foam": lambda i: prm[i]["big"] + prm[i]["small"] / 100, "labyrinth": lambda i: prm[i]["ell"],
           "stretched_labyrinth": lambda i: prm[i]["aspect"], "jittered_running_bond": lambda i: prm[i]["rows"],
           "strut_network": lambda i: prm[i]["struts"]}[f]
    srt = sorted(m, key=key)
    sel = [srt[int(round(q * (len(srt) - 1)))] for q in (0, 0.33, 0.67, 1.0)]
    fmt = {"bimodal_foam": lambda p: f"{p['big']} large + {p['small']} small",
           "labyrinth": lambda p: f"corr. length {p['ell']:.1f} px",
           "stretched_labyrinth": lambda p: f"{p['ell']:.1f} px, aspect {p['aspect']:.1f}",
           "jittered_running_bond": lambda p: f"{p['rows']} rows", "strut_network": lambda p: f"{p['struts']} struts"}[f]
    return [(i, fmt(prm[i])) for i in sel]


def draw():
    Z, INK, RULE = st.Z, st.INK, st.RULE
    meta = M.read_csv(M.RES / "library.csv")
    lib = np.load(M.RES / "library.npz")
    ids = [m["id"] for m in meta]
    prm = {m["id"]: json.loads(m["params"]) if m["params"] else {} for m in meta}
    W, H = 7.2, 4.75
    fig = plt.figure(figsize=(W, H))
    ink_map = LinearSegmentedColormap.from_list("ink", ["#ffffff", BOARD_INK])
    ts = 0.66

    def tile(x, y, i, lb):
        img = lib["img__" + i].astype(float)
        if img.shape[0] != img.shape[1]:
            img = img[:img.shape[1], :] if img.shape[0] > img.shape[1] else img[:, :img.shape[0]]
        a = st.ax_in(fig, x, y, ts, ts)
        st.imshow_hi(a, np.tile(img, (2, 2)), origin="upper", cmap=ink_map, vmin=0, vmax=1)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_color(RULE)
            s.set_linewidth(0.5)
        if lb:
            fig.text((x + ts / 2) / W, (y - 0.03) / H, lb, ha="center", va="top", fontsize=Z.S, color=INK)
    fig.text(0.02 / W, (H - 0.04) / H, "canonical motifs", ha="left", va="top", fontsize=Z.B, color=INK)
    mot = [("running_bond", st.label("running_bond")), ("squashed_honeycomb", st.label("squashed_honeycomb")),
           ("regular_hexagon", st.label("regular_hexagon") + "*"), ("voronoi_foam", st.label("voronoi_foam")),
           ("glass_sponge", "glass sponge"), ("hierarchical", "hierarchical"), ("triangulated", "triangulated")]
    for k, (i, lb) in enumerate(mot):
        tile(0.10 + k * 1.0, H - 0.98, i, lb)
    fig.text(0.02 / W, (H - 1.24) / H, "random structures (4 of 40 per family, solid fraction 0.350)", ha="left",
             va="top", fontsize=Z.B, color=INK)
    out = {}
    for b, f in enumerate(M.FAMS):
        bx = 0.10 + (b % 2) * 3.58
        by = H - 1.54 - (b // 2) * 1.13 - ts
        fig.lines.append(Line2D([(bx + 0.04) / W], [(by + ts + 0.10) / H], transform=fig.transFigure, marker="o",
                                ms=3.6, ls="", mfc="white" if M.FAM_OPEN[f] else M.FAM_COL[f], mec=M.FAM_COL[f],
                                mew=0.8))
        fig.text((bx + 0.11) / W, (by + ts + 0.10) / H, M.FAM_NAME[f], ha="left", va="center", fontsize=Z.B,
                 color=INK)
        out[f] = picks(ids, prm, f)
        for k, (i, sub) in enumerate(out[f]):
            tile(bx + k * 0.86, by, i, "")
            fig.text((bx + k * 0.86 + ts / 2) / W, (by - 0.03) / H, two_lines(sub), ha="center", va="top",
                     fontsize=Z.S, color=INK, linespacing=1.1)
    assert all(len(v) == 4 for v in out.values()), out
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, st.SI_TEXTWIDTH / 7.2, tight=False, extra=SI_RC)


if __name__ == "__main__":
    main()
