#!/usr/bin/env python3
"""SI Fig. S19, joint image-text space: for each of the twelve structures of the single-rater naming study, its own
blind description (motif; biological analogue), the phrase nearest to its image in the gap-corrected CLIP space (full
512 dimensions) and the owner of that phrase.

Data: analysis/morphology/provenance/single_rater_naming/joint_space_original.json (the stored result of the original
run) and descriptions_reconstructed.json; cell images from analysis/morphology/results/library.npz.
Output: out/si_fig19_joint_space.pdf / .png.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import morphology as M
import style as st

NAME = "si_fig19_joint_space"
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}
ORDER = ["crax_womega", "crax_wu", "crax_wu_lv", "simp_komega", "simp_ku", "voronoi_foam", "running_bond",
         "regular_hexagon", "squashed_honeycomb", "glass_sponge", "triangulated", "hierarchical"]


def in_palette(i):
    try:
        st.key(i)
        return True
    except KeyError:
        return False


def name(i):
    return st.label(i) if in_palette(i) else i.replace("_", " ")


def draw():
    Z, INK, RULE, NAVY, SOFT = st.Z, st.INK, st.RULE, st.NAVY, st.SOFT
    J, owner, desc = M.joint_space()
    lib = np.load(M.RES / "library.npz")
    ims = {im["id"]: im for im in J["images"]}
    W, H = 7.2, 3.85
    fig = plt.figure(figsize=(W, H))
    xt, xn, xo, xm, xp, xw = 0.04, 0.32, 1.42, 4.16, 4.27, 6.06
    yh = H - 0.10
    for x, txt in ((xn, "structure"), (xo, "its blind description\n(motif; biological analogue)"),
                   (xp - 0.11, "nearest phrase\nto the image"), (xw, "phrase owner")):
        fig.text(x / W, yh / H, txt, ha="left", va="top", fontsize=Z.S, color=INK, linespacing=1.05)
    nav_map = LinearSegmentedColormap.from_list("nav", ["#ffffff", NAVY])
    ink_map = LinearSegmentedColormap.from_list("ink", ["#ffffff", SOFT])
    rh, y = 0.262, H - 0.50
    for r, i in enumerate(ORDER):
        if r in (3, 5):
            y -= 0.06
        im = ims[i]
        whose = owner.get(im["nearest_phrase"], set())
        own = i in whose
        crax = i.startswith("crax")
        img = lib["img__" + i].astype(float)
        if img.shape[0] != img.shape[1]:
            img = img[:img.shape[1], :] if img.shape[0] > img.shape[1] else img[:, :img.shape[0]]
        a = st.ax_in(fig, xt, y - 0.11, 0.22, 0.22)
        st.imshow_hi(a, np.tile(img, (2, 2)), origin="upper", cmap=nav_map if crax else ink_map, vmin=0, vmax=1)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_color(RULE)
            s.set_linewidth(0.5)
        fig.text(xn / W, y / H, name(i), ha="left", va="center", fontsize=Z.S,
                 color=st.color(i) if in_palette(i) else INK, fontweight="bold" if crax else "normal")
        d = desc[i]
        bio = d["bio"].split("—")[0].strip()
        fig.text(xo / W, y / H, f"“{d['motif']}”; “{bio}”", ha="left", va="center", fontsize=Z.S, color=INK)
        fig.lines.append(Line2D([xm / W], [y / H], transform=fig.transFigure, marker="o", ms=3.8, ls="",
                                mfc=NAVY if own else "white", mec=NAVY, mew=0.8))
        tag = "" if own else ("class anchor word" if not whose else ",\n".join(sorted(name(w) for w in whose)))
        fig.text(xp / W, y / H, f"“{im['nearest_phrase']}”", ha="left", va="center", fontsize=Z.S, color=INK)
        if tag:
            fig.text(xw / W, y / H, tag, ha="left", va="center", fontsize=Z.S, color=INK, linespacing=1.0)
        y -= rh
    yb = 0.07
    fig.lines.append(Line2D([xm / W], [yb / H], transform=fig.transFigure, marker="o", ms=3.8, ls="", mfc=NAVY,
                            mec=NAVY, mew=0.8))
    fig.text((xm + 0.08) / W, yb / H, f"own description ({J['own_nearest']} of 12)", fontsize=Z.S, color=INK,
             va="center")
    fig.lines.append(Line2D([(xm + 1.40) / W], [yb / H], transform=fig.transFigure, marker="o", ms=3.8, ls="",
                            mfc="white", mec=NAVY, mew=0.8))
    fig.text((xm + 1.48) / W, yb / H, "another phrase (its owner)", fontsize=Z.S, color=INK, va="center")
    return fig


def main():
    st.render(draw, NAME, st.SI_TEXTWIDTH, st.SI_TEXTWIDTH / 7.2, tight=False, extra=SI_RC)


if __name__ == "__main__":
    main()
