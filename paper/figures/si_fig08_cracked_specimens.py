#!/usr/bin/env python3
"""SI Fig. S8, virtual cracked specimens: (a) the SENT specimen (CRAX-WΩ at phi = 0) with its seeded crack, boundary
conditions and dimensions, and the definition of the lattice angle phi; (b) the compact-tension specimen (solid frame,
lattice ligament, pin holes, bearing arcs, elastic bearing rings, notch to a/W = 0.50); (c) CT pin force against pin
displacement at phi = 0 at l_ch/L = 1.64 and 0.103 (realization 0, dots at the peak load); (d) CT crack paths at
phi = 0 and 90 deg (damage of realization 0 on the last stored frame, traced main cracks of realizations 1-3).

Data: data/cracked_specimens/specimen_figure_cache.npz and specimen_figure_numbers.json, extracted from the specimen
runs with the production code (geometry and node sets of the solver's own mesh, stored densities and damage frames,
traced cracks); the raw fields are in the Zenodo record (compact_tension_fields).
Output: out/si_fig08_cracked_specimens.pdf / .png (drawn at the SI text width).
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyArrowPatch, Polygon, Rectangle
from scipy import ndimage as ndi

import style as st

NAME = "si_fig08_cracked_specimens"
KEYS_PRODUCTION = ["crax_womega", "crax_wu", "crax_wu_lv", "running_bond", "squashed_honeycomb", "regular_hexagon"]
KEYS_PRINTED = KEYS_PRODUCTION + ["crax_mwomega"]
DMG_SETS = [(k, "production") for k in KEYS_PRODUCTION] + [("crax_mwomega", "printed")]   # CRAX-MWΩ only simulated at 0.103
LAB_PHI0, LAB_PHI90 = "090", "000"            # lattice label L; phi = (L - 90) mod 180
SEED = "#f2a900"                              # crack seed (amber; no design uses it)
RINGC = "#9ec5e8"                             # outline of the elastic bearing rings
DAMAGE = LinearSegmentedColormap.from_list("damage", [(0, 0, 0, 0), to_rgba("#d86e5e", 0.9), to_rgba("#7a1f1a", 1.0)])
WHITE = dict(boxstyle="square,pad=0.08", fc="white", ec="none")
TWO_LINES = {"squashed honeycomb": "squashed\nhoneycomb", "regular hexagon": "regular\nhexagon",
             "running bond": "running\nbond"}


def main():
    st.apply()
    FS, FSS, NAVY, WALLS = st.BODY, st.SMALL, st.NAVY, st.WALLS
    z = np.load(st.DATA / "cracked_specimens" / "specimen_figure_cache.npz")
    nums = json.loads((st.DATA / "cracked_specimens" / "specimen_figure_numbers.json").read_text())
    h = 0.01                                           # element size of every finite specimen (cells)
    FIG_H = 4.30
    fig = plt.figure(figsize=(6.5, FIG_H))
    B = st.Box(fig)

    def geo_ax(x_in, y_in, xlim, ylim, s):
        ax = B.ax(x_in, y_in, (xlim[1] - xlim[0]) * s, (ylim[1] - ylim[0]) * s)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    def show(ax, A, extent, **kw):
        ax.imshow(**st.hi(ax, A, origin="lower", extent=extent), origin="lower", **kw)

    def arrow(ax, p0, p1, lw=0.6, color="black", z=6, hw=0.40, hl=0.55):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_width={hw},head_length={hl}", mutation_scale=6,
                                     lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z))

    def dim(ax, p0, p1, text, rot=0, ha="center", va="center", off=(0.0, 0.0)):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>,head_width=0.22,head_length=0.45", mutation_scale=6,
                                     lw=0.5, color="black", shrinkA=0, shrinkB=0, zorder=6))
        mx, my = (p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1]
        return ax.text(mx, my, text, fontsize=FSS, rotation=rot, ha=ha, va=va, zorder=7, bbox=WHITE)

    def hatch_ground(ax, x0, x1, y, depth, step):
        ax.plot([x0, x1], [y, y], color="black", lw=0.7, zorder=6, solid_capstyle="butt")
        for xv in np.arange(x0, x1 - 0.5 * step, step):
            ax.plot([xv, xv + 0.8 * depth], [y - depth, y], color="black", lw=0.4, zorder=6)

    # ------------------------------------------------------------------ (a) SENT
    sp = nums["sent"]["protocol"]
    Ws, Hs = float(sp["width"]), float(sp["height"])
    s_a = 0.163                                        # in per cell
    axA = geo_ax(0.10, 2.40, (-1.00, Ws + 1.30), (-1.30, Hs + 0.95), s_a)
    show(axA, z["sent_rho"].astype(float), (0, Ws, 0, Hs), cmap=st.DESIGN, vmin=0, vmax=1, zorder=1)
    axA.add_patch(Rectangle((0, 0), Ws, Hs, fill=False, lw=0.4, ec=NAVY, zorder=2))
    cr = z["sent_crack"]                               # seeded crack: the d = 1 node row (mid-height, x <= a)
    axA.plot([cr[:, 0].min(), cr[:, 0].max()], [cr[0, 1]] * 2, color=SEED, lw=1.5, solid_capstyle="butt", zorder=5)
    axA.text(0.10, cr[0, 1] + 0.30, f"$a$ = {nums['sent']['crack_fraction']:.2f}$W$", fontsize=FSS, ha="left",
             va="bottom", zorder=7, bbox=WHITE)
    for xv in np.arange(0.5, Ws, 1.0):                 # top edge: u_y = u on every node, u_x free
        arrow(axA, (xv, Hs + 0.06), (xv, Hs + 0.78))
    axA.text(Ws + 0.22, Hs + 0.42, "$u_y = u$", fontsize=FSS, ha="left", va="center")
    hatch_ground(axA, 0, Ws, -0.02, 0.30, 0.32)        # bottom edge: u_y = 0 on every node
    ux = np.asarray(nums["sent"]["ux_nodes"])          # ... and u_x = 0 at one node
    axA.plot(ux[:, 0], ux[:, 1] + 0.02, marker="^", ms=4.0, mfc="white", mec="black", mew=0.6, ls="none", zorder=8)
    axA.text(Ws + 0.24, 0.36, "$u_y = 0$", fontsize=FSS, ha="left", va="center")
    axA.text(Ws + 0.24, -0.46, "△: $u_x = 0$", fontsize=FSS, ha="left", va="center")
    g = float(sp["grip_strip_depth"])                  # solid grip strips, 0.5 cell
    for yb in (Hs - g, 0.0):
        axA.plot([Ws + 0.08, Ws + 0.18, Ws + 0.18, Ws + 0.08], [yb, yb, yb + g, yb + g], color="black", lw=0.45)
    axA.text(Ws + 0.24, Hs - g / 2 - 0.05, "grip", fontsize=FSS, ha="left", va="top")
    dim(axA, (0, -0.95), (Ws, -0.95), f"$W$ = {Ws:.0f}")
    dim(axA, (-0.55, 0), (-0.55, Hs), f"$H$ = {Hs:.0f}", rot=90)
    # phi glyph (drawn at phi = 30 deg): the lattice is turned clockwise by the label, so the cell x axis lies at
    # 90 - phi from the specimen x axis and phi is the load axis counterclockwise from the cell x axis
    gax = B.ax(1.74, 2.76, 0.60, 0.80)
    gax.set_xlim(-0.75, 1.10)
    gax.set_ylim(-1.30, 1.17)
    gax.set_aspect("equal")
    gax.axis("off")
    phd = 30.0
    th = np.deg2rad(90 - phd)
    ex, ey = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    q = 0.36
    gax.add_patch(Polygon([-q * ex - q * ey, q * ex - q * ey, q * ex + q * ey, -q * ex + q * ey], closed=True,
                          fc=to_rgba(NAVY, 0.15), ec=NAVY, lw=0.6, zorder=2))
    arrow(gax, (0, -1.0), (0, 1.15), lw=0.6, z=3)
    arrow(gax, (0, 1.0), (0, -1.15), lw=0.6, z=3)
    arrow(gax, (0, 0), tuple(1.25 * ex), lw=0.8, color=NAVY, z=4)
    gax.text(*(1.25 * ex + np.array([-0.02, -0.30])), "cell $x$", fontsize=FSS, ha="left", va="center")
    gax.add_patch(Arc((0, 0), 1.10, 1.10, theta1=90 - phd, theta2=90, lw=0.6, color="black", zorder=5))
    am = np.deg2rad(90 - phd / 2)
    gax.text(0.82 * np.cos(am), 0.82 * np.sin(am), r"$\phi$", fontsize=FS, ha="center", va="center")
    gax.text(0.0, -1.20, "load", fontsize=FSS, ha="center", va="top")

    # ------------------------------------------------------------------ (b) CT
    gc = nums["ct"]["geometry_cells"]
    info = nums["ct"]["info"]
    Lc, Hc, Wc = gc["length"], gc["height"], gc["W"]
    hx, (hy_lo, hy_up), r = gc["hole_x"], gc["hole_y"], gc["hole_radius"]
    s_b = 0.1035
    axB = geo_ax(2.38, 2.40, (-3.25, Lc + 0.25), (-1.95, Hc + 0.95), s_b)
    rc = z["ct_rho"].astype(float)
    show(axB, rc, (0, rc.shape[1] * h, 0, rc.shape[0] * h), cmap=st.DESIGN, vmin=0, vmax=1, zorder=1)
    ring = z["ct_ring"].astype(float)                  # elastic bearing ring (strength, toughness x 100)
    axB.contour(np.arange(ring.shape[1]) * h + h / 2, np.arange(ring.shape[0]) * h + h / 2, ring, levels=[0.5],
                colors=[RINGC], linewidths=0.45, zorder=3)
    up, lo, uxn = z["ct_up"], z["ct_lo"], z["ct_ux"]   # bearing-arc node sets and the two u_x = 0 apex nodes
    for nset in (up, lo):
        axB.plot(nset[:, 0], nset[:, 1], ls="none", marker="o", ms=1.2, mfc="black", mec="none", zorder=6)
    axB.plot(uxn[:, 0], uxn[:, 1], ls="none", marker="o", ms=2.6, mfc="white", mec="black", mew=0.5, zorder=7)
    arrow(axB, (hx, hy_up - 0.60 * r), (hx, hy_up + 0.28 * r), lw=0.7)
    hatch_ground(axB, hx - 0.42, hx + 0.42, hy_lo - 0.55 * r, 0.20, 0.21)
    axB.plot([hx, hx], [hy_lo - 0.55 * r, hy_lo - 0.97 * r], color="black", lw=0.6, zorder=6)
    arc = float(info["pin_arc_deg"])
    for sg in (-1, 1):                                 # +-15 deg limits of the upper bearing arc
        a_ = np.deg2rad(90 + sg * arc)
        axB.plot([hx + 0.42 * r * np.cos(a_), hx + 0.98 * r * np.cos(a_)],
                 [hy_up + 0.42 * r * np.sin(a_), hy_up + 0.98 * r * np.sin(a_)], color="black", lw=0.4,
                 ls=(0, (2, 1)), zorder=6)
    axB.plot([hx, hx], [-0.25, Hc + 0.25], color="black", lw=0.45, ls=(0, (5, 1.5, 1, 1.5)), zorder=4)   # load line
    cc = z["ct_crack"]
    axB.plot([cc[:, 0].min(), cc[:, 0].max()], [cc[0, 1]] * 2, color=SEED, lw=1.6, solid_capstyle="butt", zorder=5)
    fr = gc["frame_to_x"]
    yb = Hc + 0.28
    for xa_, xb_, lab in ((0.0, fr, "solid frame"), (fr, Lc, "lattice ligament")):
        axB.plot([xa_ + 0.05, xa_ + 0.05, xb_ - 0.05, xb_ - 0.05], [yb - 0.12, yb, yb, yb - 0.12], color="black",
                 lw=0.45)
        axB.text((xa_ + xb_) / 2, yb + 0.06, lab, fontsize=FSS, ha="center", va="bottom")
    axB.text(-0.25, hy_up + 0.55 * r, f"±{arc:.0f}° arc", fontsize=FSS, ha="right", va="center")
    axB.text(-0.25, hy_up - 0.15 * r, "$u_y = u$", fontsize=FSS, ha="right", va="center")
    axB.text(-0.25, hy_lo - 0.15 * r, "$u_y = 0$", fontsize=FSS, ha="right", va="center")
    axB.text(-0.25, gc["crack_plane_y"], "notch", fontsize=FSS, ha="right", va="center")
    a_c = info["crack_x_to"]
    for xv, y_end in ((hx, -1.75), (a_c, -0.65), (Lc, -1.75)):
        axB.plot([xv, xv], [-0.05, y_end], color="black", lw=0.35, zorder=4)
    dim(axB, (hx, -0.50), (a_c, -0.50), f"$a$ = {info['a_over_W']:.2f}$W$")
    dim(axB, (hx, -1.50), (Lc, -1.50), f"$W$ = {Wc:.1f}")

    # ------------------------------------------------------------------ (c) curves
    xc, wc = 4.83, 1.50
    axc = [B.ax(xc, 3.50, wc, 0.64), B.ax(xc, 2.58, wc, 0.64)]
    for ax, reg, keys, ttl, xmax in ((axc[0], "production", KEYS_PRODUCTION, r"$\ell_{ch}/L$ = 1.64", 0.24),
                                     (axc[1], "printed", KEYS_PRINTED, r"$\ell_{ch}/L$ = 0.103", 0.09)):
        for k in keys[::-1]:
            c = z[f"curve/{reg}/{k}/0"]
            u_, P_ = np.r_[0.0, c[0]], np.r_[0.0, c[1]]
            anc = k == "crax_womega"
            ax.plot(u_, P_, color=st.color(k), lw=1.15 if anc else 0.75, zorder=4 if anc else 3)
            j = int(np.argmax(P_))
            ax.plot(u_[j], P_[j], "o", ms=3.0, color=st.color(k), mec="white", mew=0.3, zorder=5)
        ax.set_xlim(0, xmax)
        ax.text(0.99, 1.0, ttl, transform=ax.transAxes, fontsize=FSS, ha="right", va="top")
        ax.tick_params(labelsize=FSS, length=2.0, pad=1.5)
    axc[0].set_ylim(0, 0.040)
    axc[0].set_yticks([0, 0.02, 0.04])
    axc[1].set_ylim(0, 0.022)
    axc[1].set_yticks([0, 0.01, 0.02])
    axc[0].set_xticks([0, 0.08, 0.16, 0.24])
    axc[1].set_xticks([0, 0.03, 0.06, 0.09])
    for ax in axc:
        ax.set_yticklabels([f"{v:g}" for v in ax.get_yticks()])
        ax.set_xticklabels([f"{v:g}" for v in ax.get_xticks()])
    axc[1].set_xlabel("pin displacement $u$ (cells)", fontsize=FS, labelpad=1.5)
    B.text(xc - 0.36, 2.58 + (3.50 + 0.64 - 2.58) / 2, "pin force $P$ (code units)", rotation=90, fontsize=FS,
           ha="center", va="center")
    B.text(xc + wc / 2, FIG_H - 0.02, r"compact tension, $\phi$ = 0°", fontsize=FS, ha="center", va="top")

    # ------------------------------------------------------------------ (d) crack paths
    x0, x1, y0, y1 = nums["window"]
    tw = 0.69
    th_ = tw * (y1 - y0) / (x1 - x0)
    xs0, ytop = 0.40, 1.78
    gap, sep = 0.04, 0.10                              # sep: extra space before the l_ch/L = 0.103 column
    dil = 4                                            # display dilation of the damage field (elements, disk)
    yy_, xx_ = np.mgrid[-dil:dil + 1, -dil:dil + 1]
    disk = (xx_ ** 2 + yy_ ** 2) <= dil ** 2 + 0.5
    xcol = [xs0 + ci * (tw + gap) + (sep if reg == "printed" else 0.0) for ci, (_, reg) in enumerate(DMG_SETS)]
    for ci, (k, reg) in enumerate(DMG_SETS):
        xl = xcol[ci]
        nm = TWO_LINES.get(st.label(k), st.label(k))
        B.text(xl + tw / 2, ytop + 0.04, nm, fontsize=FS, color=st.color(k), ha="center", va="bottom",
               linespacing=0.95)
        for ri, lab in enumerate((LAB_PHI0, LAB_PHI90)):
            ax = B.ax(xl, ytop - (ri + 1) * th_ - ri * gap, tw, th_)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(True)
                sp_.set_linewidth(0.4)
                sp_.set_color("#8b8f98")
            R = z[f"rho/{k}/{lab}"].astype(float)
            D = z[f"dmg/{k}/{lab}"].astype(float)
            show(ax, R, (x0, x0 + R.shape[1] * h, y0, y0 + R.shape[0] * h), cmap=WALLS, vmin=0, vmax=1, zorder=1)
            Dd = ndi.grey_dilation(D, footprint=disk)
            show(ax, np.where(Dd < 0.05, 0.0, Dd), (x0 - h / 2, x0 + (D.shape[1] - 0.5) * h, y0 - h / 2,
                                                     y0 + (D.shape[0] - 0.5) * h), cmap=DAMAGE, vmin=0, vmax=1, zorder=2)
            for i in (1, 2, 3):
                pth = z[f"path/{k}/{lab}/{i}"]
                ax.plot(pth[:, 0], pth[:, 1], color="black", lw=0.45, alpha=0.85, zorder=4)
            ax.plot([cc[:, 0].min(), cc[:, 0].max()], [cc[0, 1]] * 2, color=SEED, lw=1.3, solid_capstyle="butt",
                    zorder=5)
            if k == "regular_hexagon" and lab == LAB_PHI90:  # 60-degree period: phi 90 is the 30-degree class
                ax.text(0.04, 0.96, "≡ 30°", transform=ax.transAxes, fontsize=FSS, ha="left", va="top", zorder=8,
                        bbox=WHITE)
    for ri, lab in enumerate(("0°", "90°")):
        B.text(xs0 - 0.05, ytop - (ri + 0.5) * th_ - ri * gap, r"$\phi$ = " + lab, fontsize=FS, ha="right",
               va="center", rotation=90)
    yg = ytop + 0.34
    n16 = sum(1 for _, reg in DMG_SETS if reg == "production")
    for xa_, xb_, lab in ((xcol[0], xcol[n16 - 1] + tw, r"$\ell_{ch}/L$ = 1.64"),
                          (xcol[n16], xcol[-1] + tw, r"$\ell_{ch}/L$ = 0.103")):
        B.hline(xa_ + 0.02, xb_ - 0.02, yg, color="black", lw=0.45)
        B.text((xa_ + xb_) / 2, yg + 0.025, lab, fontsize=FSS, ha="center", va="bottom")
    xsep = (xcol[n16 - 1] + tw + xcol[n16]) / 2
    B.vline(xsep, ytop - 2 * th_ - gap, yg + 0.12, color="#8b8f98", lw=0.5)
    xr = xcol[-1] + tw + 0.08                          # right block: legend of (c), damage scale
    hl = [Line2D([], [], color=st.color(k), lw=1.15 if k == "crax_womega" else 0.75, marker="o", ms=3.0, mec="white",
                 mew=0.3) for k in KEYS_PRINTED]
    nl = [TWO_LINES.get(st.label(k), st.label(k)) for k in KEYS_PRINTED]
    nl[-1] = nl[-1] + "*"
    lax = B.ax(xr, 0.80, 6.5 - xr, yg + 0.10 - 0.80)
    lax.axis("off")
    lax.legend(hl, nl, loc="upper left", frameon=False, fontsize=FSS, handlelength=1.2, handletextpad=0.35,
               borderaxespad=0.0, labelspacing=0.28, borderpad=0.0)
    B.text(xr, 0.62, "* in c, $\\ell_{ch}/L$\n= 0.103 only", fontsize=FSS, ha="left", va="center", linespacing=1.0)
    cax = B.ax(xr + 0.03, 0.20, 0.72, 0.07)
    grad = np.linspace(0, 1, 256)[None, :]
    cax.imshow(np.zeros_like(grad), cmap=WALLS, vmin=0, vmax=1, aspect="auto", extent=(0, 1, 0, 1))
    cax.imshow(np.where(grad < 0.05, 0.0, grad), cmap=DAMAGE, vmin=0, vmax=1, aspect="auto", extent=(0, 1, 0, 1))
    cax.set_yticks([])
    cax.set_xticks([0, 1])
    cax.set_xticklabels(["0", "1"])
    cax.tick_params(labelsize=FSS, length=1.5, pad=1.0)
    for sp_ in cax.spines.values():
        sp_.set_visible(True)
        sp_.set_linewidth(0.4)
    B.text(xr + 0.39, 0.31, "damage $d$", fontsize=FSS, ha="center", va="bottom")
    B.letter("a", 0.0, FIG_H)
    B.letter("b", 2.30, FIG_H)
    B.letter("c", 4.36, FIG_H)
    B.letter("d", 0.0, ytop + 0.50)
    st.save_figure(fig, NAME)


if __name__ == "__main__":
    main()
