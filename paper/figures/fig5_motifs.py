#!/usr/bin/env python3
"""Panel functions of the motif study, and the page composer of the merged figures. The former Fig. 5 (motifs) was
merged with the former Fig. 6 (mechanisms) into the main-text Fig. 5 on 2026-11-09; this module draws no figure of its
own (run as a script it renders the main-text Fig. 5 through fig5_motifs_failure.py, so make_all.py keeps working).
Its panels are used by

  fig5_motifs_failure.py   main-text Fig. 5a (key: every cell of the figure as a 2 x 2 tile above its name / marker),
                           5b (CRAX designs beside their nearest random structure; DINOv2 image embedding), 5c (cell
                           topology mu2 against pore-size polydispersity)
  si_fig17_motifs.py         SI Fig. S17a (DINOv2 distance to the nearest motif), S17b (strut-thickness fingerprint),
                           S17c (blind raters), S17d (open-weight vision-language model)

Data: analysis/morphology/results/ (library.csv / library.npz: ids, families and binary cell images; descriptors.csv,
descriptor_classes.csv, descriptor_fingerprints.csv; motif_distance_table.csv / motif_distance_summary.json; rater
answers and summary; vlm_table.csv) and data/morphology/embeddings.npz (stored DINOv2 / CLIP embeddings), read and
checked through morphology.py. Nothing is re-embedded or re-rated; every quoted number goes to morphology.CLAIMS.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import morphology as M
import style as st

FS_BODY, FS_SMALL, FS_TICK, FS_TITLE = st.BODY, st.SMALL, st.BODY, st.TITLE
FULL_W, MUTE, NAVY, SOFT, TEXT = st.FULL_W, st.MUTE, st.NAVY, st.SOFT, st.TEXT
PT = 1 / 72                                                           # in per pt
FS_ANN = 7.5                                                          # dense in-plot annotations
BOX = dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.75)   # legibility over the point clouds
XSTRIP, WSTRIP = 4.98, 1.90                                           # strip axes (x, width; in, page coordinates)
FAM_COL, FAM_OPEN, TRIO = M.FAM_COL, M.FAM_OPEN, M.TRIO
OTHER_CRAX = MUTE                                                     # CRAX SI designs without a palette colour
OTHER_MOTIF = SOFT                                                    # motifs without a palette colour (open)
NAV = LinearSegmentedColormap.from_list("nav", ["#ffffff", NAVY])
SOFT_MAP = LinearSegmentedColormap.from_list("soft", ["#ffffff", SOFT])
# the eight other CRAX designs of the SI (grey dots in 5b, 5c, S17a, S17b), in the order of the key's 3 x 3 grid
OTHER_CRAX_IDS = ["crax_womega_certification_steps", "crax_wu_certification_steps", "crax_mpomega", "crax_mwomega_0p6",
                  "crax_mpomega_0p6", "warm_start_beta16", "warm_start_beta8", "warm_start_beta4"]


# ------------------------------------------------------------------ markers
def fam_scatter(ax, x, y, f, s=7, z=2, lw=0.55):
    col = FAM_COL[f]
    if FAM_OPEN[f]:
        ax.scatter(x, y, s=s, facecolor="white", edgecolor=col, lw=lw, zorder=z)
    else:
        ax.scatter(x, y, s=s, facecolor=col, edgecolor="white", lw=0.25, alpha=0.9, zorder=z)


def in_palette(i):
    try:
        st.key(i)
        return True
    except KeyError:
        return False


def design_points(ax, xs, ys, ids_, big=46, mid=24):
    """every design / motif as a circle in its palette colour (neutral grey without one); layers: other CRAX,
    palette designs and motifs, the main-text trio (CRAX-WΩ on top), the other motifs as open rings above"""
    order = {"crax_womega": 10.3, "crax_wu": 10.2, "crax_wu_lv": 10.1}
    for x, y, i in zip(xs, ys, ids_):
        if i in TRIO:
            ax.scatter([x], [y], s=big, facecolor=st.color(i), edgecolor="white", lw=0.6, zorder=order[i])
        elif in_palette(i):
            ax.scatter([x], [y], s=mid, facecolor=st.color(i), edgecolor="white", lw=0.5, zorder=9)
        elif i in ("glass_sponge", "hierarchical", "triangulated"):
            ax.scatter([x], [y], s=20, facecolor="none", edgecolor=OTHER_MOTIF, lw=0.9, zorder=11)
        else:
            ax.scatter([x], [y], s=12, facecolor=OTHER_CRAX, edgecolor="white", lw=0.4, zorder=8)


# ------------------------------------------------------------------ strips (one row per population)
def strip_rows(ax, rows, xlab, xlim, ref_line=None):
    rng = np.random.default_rng(3)
    n = len(rows)
    for r, (lab, kind, vals, rid) in enumerate(rows):
        y = n - 1 - r
        vals = np.asarray(vals, float)
        if kind in FAM_COL:
            fam_scatter(ax, vals, y + rng.uniform(-0.22, 0.22, len(vals)), kind, s=7)
            med = np.nanmedian(vals)
            ax.plot([med, med], [y - 0.36, y + 0.36], color=FAM_COL[kind], lw=1.6, solid_capstyle="butt", zorder=3)
        else:
            design_points(ax, vals, np.full(len(vals), y, float), rid, big=34, mid=20)
        ax.text(xlim[0] - 0.03 * (xlim[1] - xlim[0]), y, lab, ha="right", va="center", fontsize=FS_BODY, color=TEXT)
    if ref_line is not None:
        ax.axvline(ref_line, color=MUTE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*xlim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlab, fontsize=FS_BODY, labelpad=2, loc="right")
    ax.tick_params(axis="x", labelsize=FS_TICK, length=2.5, pad=1.5)
    ax.grid(True, axis="x", color=M.RULE, lw=0.5, zorder=0)


def strip_data(meta, ids, values):
    fam = np.array([m["family"] for m in meta])
    crax = [k for k, mm in enumerate(meta) if mm["sub"] == "CRAX"]
    mot = [ids.index(i) for i in M.MOTIFS]
    rows = [("CRAX designs", "crax", values[crax], [ids[k] for k in crax]),
            ("canonical motifs", "motif", values[mot], list(M.MOTIFS))]
    return rows + [(M.FAM_NAME[f], f, values[fam == f], None) for f in M.FAMS]


def panel_motif_distance(fig_name, meta, ids, emb, size_pt=(230.57, 164.0), origin_pt=(274.0, -1.12)):
    """SI Fig. S17a: DINOv2 distance to the nearest canonical motif (1 = median spacing of the motifs) for the CRAX
    designs, the motifs and the 240 random structures. The strip axes keep the page position of the former two-panel
    layout (XSTRIP); origin_pt = page position (pt, from the left and from the bottom of the former panel) of this
    panel's lower-left corner."""
    fig = plt.figure(figsize=(size_pt[0] * PT, size_pt[1] * PT))
    B = st.Box(fig, -origin_pt[0] * PT, -origin_pt[1] * PT)
    ya0, ya1 = 0.30, 2.74 - 0.74
    ax = B.ax(XSTRIP, ya0, WSTRIP, ya1 - ya0)
    strip_rows(ax, strip_data(meta, ids, emb["dino"]["score"]), "distance to nearest motif (1 = motif spacing)",
               (0, 3.5), ref_line=1.0)
    st.text_in(fig, 8 * PT, (size_pt[1] - 17) * PT, "DINOv2 distance to the nearest motif", fontsize=FS_BODY,
               va="baseline", ha="left")
    return st.save_panel(fig, fig_name, "motif_distance")


def panel_strut_thickness(fig_name, meta, ids, cols, size_pt=(231.77, 131.0), origin_pt=(272.8, 2.28)):
    """SI Fig. S17b: strut-thickness CV (between struts) of the CRAX designs, the motifs and the random families"""
    fig = plt.figure(figsize=(size_pt[0] * PT, size_pt[1] * PT))
    B = st.Box(fig, -origin_pt[0] * PT, -origin_pt[1] * PT)
    H = 1.88
    ya0, ya1 = 0.36, H - 0.24
    ax = B.ax(XSTRIP, ya0, WSTRIP, ya1 - ya0)
    strip_rows(ax, strip_data(meta, ids, cols["strut"]), "strut-thickness CV (between struts)", (0, 0.8))
    ax.set_title("strut-thickness fingerprint", fontsize=FS_TITLE, color=TEXT, loc="left", pad=3,
                 x=-(XSTRIP - 3.80) / WSTRIP)
    return st.save_panel(fig, fig_name, "strut_thickness")


# ------------------------------------------------------------------ cell thumbnails
THUMB_UP = 3                                                          # integer pixel replication of the thumbnails


def thumb(ax, img, cmap, label, color=TEXT):
    """2 x 2 tile of a binary cell at its native pixel grid (x3 nearest replication, embedded unsampled)"""
    a = np.tile(img.astype(float), (2, 2))
    a = np.kron(a, np.ones((THUMB_UP, THUMB_UP)))
    ax.imshow(a, cmap=cmap, vmin=0, vmax=1, interpolation="none", resample=False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(M.RULE)
        s.set_linewidth(0.6)
    if label:
        ax.text(0.5, -0.04, label, transform=ax.transAxes, ha="center", va="top", fontsize=FS_ANN, color=color)


EX_NAMES = {"lloyd_voronoi": "random\nVoronoi foams", "bimodal_foam": "random\nbimodal foams",
            "jittered_running_bond": "jittered\nrunning bond", "labyrinth": "random\nlabyrinths",
            "stretched_labyrinth": "stretched\nlabyrinths", "strut_network": "random strut\nnetworks"}
EX_MOTIFS = [("glass_sponge", "glass\nsponge"), ("hierarchical", "hierarchical"), ("triangulated", "triangulated")]
KEY_ROW1 = ["crax_womega", "crax_wu", "crax_wu_lv", "crax_mwomega", "simp_ku", "simp_komega", "running_bond",
            "squashed_honeycomb", "regular_hexagon", "voronoi_foam"]
KEY_NAME = {"running_bond": "running\nbond", "squashed_honeycomb": "squashed\nhoneycomb",
            "regular_hexagon": "regular\nhexagon", "voronoi_foam": "Voronoi\nfoam"}


def representatives(meta, ids, E):
    """one random structure per family: the member closest (cosine) to its family's mean DINOv2 embedding"""
    fam = np.array([m["family"] for m in meta])
    grp = np.array([m["group"] for m in meta])
    X = E["dino"]
    out = {}
    for f in M.FAMS:
        k = np.nonzero((fam == f) & (grp == "random"))[0]
        mvec = X[k].mean(0)
        mvec = mvec / np.linalg.norm(mvec)
        j = k[int(np.argmax(X[k] @ mvec))]
        out[f] = ids[j]
        M.claim(f"example_{f}", f"example thumbnail for '{M.FAM_NAME[f]}' (key, Fig. 5a, second row)",
                f"{ids[j]} (params {meta[j]['params']})", "data/morphology/embeddings.npz + library.csv")
    return out


def panel_key(fig_name, meta, ids, E, lib):
    """main-text Fig. 5a, the key of the whole figure: every cell that Fig. 5 plots as a 2 x 2 tile (navy on white,
    native grid) above its name and marker. Row 1: the CRAX designs and SIMP baselines, the canonical cells (coloured
    names, no marker). Row 2: one example of each random family (the member closest to its family's mean DINOv2
    embedding; family marker), the other motifs (open ring) and the eight other CRAX designs of the SI as a 3 x 3 grid
    of single cells with the grey dot in the free slot."""
    rep = representatives(meta, ids, E)
    row1 = [(i, KEY_NAME.get(i, st.label(i)), "design") for i in KEY_ROW1]
    row2 = [(rep[f], EX_NAMES[f], f) for f in M.FAMS] + [(i, nm, "motif") for i, nm in EX_MOTIFS]
    te, x0, rh = 0.42, 0.13, 0.80
    H = rh + te + 0.03 + 0.26
    fig = plt.figure(figsize=(FULL_W, H))
    B = st.Box(fig)
    pitch = (FULL_W - x0 - te - 0.04) / (len(row1) - 1)
    rend = fig.canvas.get_renderer()
    for r, items in enumerate((row1, row2)):
        ytop = H - 0.02 - r * rh
        for c, (i, nm, kind) in enumerate(items):
            x = x0 + c * pitch
            img = lib["img__" + i]
            if img.shape != (100, 100):                               # regular hexagon (100 x 173): square window
                img = img[:100, :100]
            thumb(B.ax(x, ytop - te, te, te), img, NAV, "")
            col = st.color(i) if kind == "design" else TEXT
            bold = "bold" if i in TRIO else "normal"
            xc = x + te / 2 + (0.0 if kind == "design" else 0.05)     # designs: coloured name, no marker
            B.text(xc, ytop - te - 0.03, nm, fontsize=FS_ANN, color=col, ha="center", va="top", linespacing=1.0,
                   fontweight=bold)
            w1 = B.text(0, 0, nm.split("\n")[0], fontsize=FS_ANN, fontweight=bold)
            ww = w1.get_window_extent(rend).width / fig.dpi
            w1.remove()
            xm, ym = x + te / 2 + 0.05 - ww / 2 - 0.07, ytop - te - 0.03 - 0.055
            if kind == "design":
                continue
            if kind == "motif":
                B.marker(xm, ym, marker="o", ms=4.0, mfc="white", mec=OTHER_MOTIF, mew=0.9)
            else:
                B.marker(xm, ym, marker="o", ms=4.2, mfc="white" if FAM_OPEN[kind] else FAM_COL[kind],
                         mec=FAM_COL[kind], mew=0.8)
    x, ytop = x0 + len(row2) * pitch, H - 0.02 - rh                  # other CRAX (SI): 3 x 3 grid of single cells
    gs = 0.02
    ts = (te - 2 * gs) / 3
    for n, i in enumerate(OTHER_CRAX_IDS):
        r_, c_ = divmod(n, 3)
        a = B.ax(x + c_ * (ts + gs), ytop - (r_ + 1) * ts - r_ * gs, ts, ts)
        a.imshow(np.kron(lib["img__" + i].astype(float), np.ones((2, 2))), cmap=NAV, vmin=0, vmax=1,
                 interpolation="none", resample=False)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(M.RULE)
            sp.set_linewidth(0.4)
    B.text(min(x + te, FULL_W - 0.02), ytop - te - 0.03, "other CRAX\n(SI)", fontsize=FS_ANN, color=TEXT, ha="right",
           va="top", linespacing=1.0, multialignment="center")
    B.marker(x + 2 * (ts + gs) + ts / 2, ytop - 2 * (ts + gs) - ts / 2, marker="o", ms=4.2, mfc=OTHER_CRAX,
             mec="white", mew=0.4)
    return st.save_panel(fig, fig_name, "key")


# ------------------------------------------------------------------ nearest random structure + DINOv2 map
def panel_nearest_pca(fig_name, meta, ids, E, emb, lib, size_pt=(271.0, 154.0), origin_pt=(0.0, 8.88)):
    """main-text Fig. 5b: the three main-text CRAX designs beside their nearest random structure (DINOv2 cosine), and
    the DINOv2 image embedding (PCA fitted on the 240 random structures + the motifs). Drawn in the coordinates of the
    former motif panel (2.74 in tall); origin_pt = position (pt, from its left and bottom) of this panel's lower-left
    corner. The composer prints it at 95 %."""
    grp = np.array([m["group"] for m in meta])
    fam = np.array([m["family"] for m in meta])
    Hb = 2.74
    fig = plt.figure(figsize=(size_pt[0] * PT, size_pt[1] * PT))
    B = st.Box(fig, -origin_pt[0] * PT, -origin_pt[1] * PT)
    ts, gap, x0 = 0.40, 0.30, 0.13
    ytop = Hb - 0.70 - ts
    B.text(x0 + ts / 2, Hb - 0.60, "CRAX", fontsize=FS_BODY, color=TEXT, ha="center", va="center")
    B.text(x0 + 1.5 * ts + gap, Hb - 0.60, "nearest random", fontsize=FS_BODY, color=TEXT, ha="center", va="center")
    short = {"bimodal_foam": "random\nbimodal foams", "lloyd_voronoi": "random\nVoronoi foams"}
    for r, i in enumerate(TRIO):
        y = ytop - r * 0.65
        a1, a2 = B.ax(x0, y, ts, ts), B.ax(x0 + ts + gap, y, ts, ts)
        nn = emb["dino"]["nearest_random"][i]
        thumb(a1, lib["img__" + i], NAV, st.label(i), color=st.color(i))
        thumb(a2, lib["img__" + nn], SOFT_MAP, short[fam[ids.index(nn)]])
    X = E["dino"]
    fit = np.isin(grp, ["random", "motif"])
    mu = X[fit].mean(0)
    _, sv, Vt = np.linalg.svd(X[fit] - mu, full_matrices=False)
    PC = (X - mu) @ Vt[:2].T
    ev = sv ** 2 / (sv ** 2).sum()
    M.claim("pca_dino", "DINOv2 PCA (fit on 240 random + 7 motifs): variance share PC1, PC2",
            f"{ev[0]:.2f}, {ev[1]:.2f}", "data/morphology/embeddings.npz (computed here)")
    ya0, ya1 = 0.30, Hb - 0.74
    ax = B.ax(1.60, ya0, 2.05, ya1 - ya0)
    for f in M.FAMS:
        m = fam == f
        fam_scatter(ax, PC[m, 0], PC[m, 1], f, s=7)
    sel = [k for k, mm in enumerate(meta) if mm["group"] in ("design", "motif")]
    design_points(ax, PC[sel, 0], PC[sel, 1], [ids[k] for k in sel])
    lab = {"crax_womega": (2, 13, "center"), "crax_wu": (6, -11, "left"), "crax_wu_lv": (5, 6, "left"),
           "running_bond": (-5, 2, "right"), "voronoi_foam": (6, 8, "left"), "simp_ku": (5, 2, "left")}
    for i, (dx, dy, ha) in lab.items():
        k = ids.index(i)
        ax.annotate(st.label(i), PC[k], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=FS_BODY if i in TRIO else FS_ANN, color=st.color(i),
                    fontweight="bold" if i in TRIO else "normal", zorder=9, bbox=BOX)
    k = ids.index("glass_sponge")
    ax.annotate("glass sponge", PC[k], xytext=(5, -1), textcoords="offset points", ha="left", va="center",
                fontsize=FS_ANN, color=TEXT, zorder=9, bbox=BOX)
    for f, txt, dxy in (("bimodal_foam", "foams", (-0.02, -0.17)),
                        ("jittered_running_bond", "jittered\nrunning bond", (0.27, -0.03)),
                        ("strut_network", "random strut\nnetworks", (0.0, 0.19))):
        c = np.median(PC[fam == f], 0)
        ax.text(c[0] + dxy[0], c[1] + dxy[1], txt, fontsize=FS_BODY, color=TEXT, ha="center", va="center",
                fontweight="bold", zorder=7, linespacing=0.95, bbox=BOX)
    labm = np.isin(fam, ["labyrinth", "stretched_labyrinth"])
    ax.text(np.median(PC[labm, 0]), PC[labm, 1].min() - 0.02, "labyrinths", fontsize=FS_BODY, color=TEXT,
            ha="center", va="top", fontweight="bold", zorder=7, bbox=BOX)
    ax.set_xlim(PC[:, 0].min() - 0.06, PC[:, 0].max() + 0.06)
    ax.set_ylim(PC[:, 1].min() - 0.14, PC[:, 1].max() + 0.06)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"PC 1 ({ev[0] * 100:.0f} %)", fontsize=FS_BODY, labelpad=2)
    ax.set_ylabel(f"PC 2 ({ev[1] * 100:.0f} %)", fontsize=FS_BODY, labelpad=2)
    ax.set_title("DINOv2 image embedding", fontsize=FS_TITLE, color=TEXT, loc="left", pad=3)
    return st.save_panel(fig, fig_name, "nearest_pca")


# ------------------------------------------------------------------ cell topology
def panel_topology(fig_name, meta, ids, cols, size=(3.20, 2.03)):
    """main-text Fig. 5c: topological disorder mu2 against pore-size polydispersity for the random structures, the
    CRAX designs and the motifs"""
    w, h = size
    fam = np.array([m["family"] for m in meta])
    fig = plt.figure(figsize=size)
    B = st.Box(fig)
    ax = B.ax(0.46, 0.34, w - 0.46 - 0.04, h - 0.34 - 0.20)
    x, y = cols["porecv"], cols["mu2"]
    for f in M.FAMS:
        m = fam == f
        fam_scatter(ax, x[m], y[m], f, s=7)
    sel = [k for k, mm in enumerate(meta) if mm["group"] == "design" and mm["sub"] == "CRAX"] + \
          [ids.index(i) for i in M.MOTIFS + ["triangulated"]]
    design_points(ax, x[sel], y[sel], [ids[k] for k in sel])
    off = {"crax_womega": (-6, 5, "right"), "crax_wu": (-6, 4, "right"), "crax_wu_lv": (6, -6, "left")}
    for i in TRIO:
        k = ids.index(i)
        dx, dy, ha = off[i]
        ax.annotate(st.label(i), (x[k], y[k]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=FS_BODY, color=st.color(i), fontweight="bold", zorder=9, bbox=BOX)
    k = ids.index("glass_sponge")
    ax.annotate("glass sponge", (x[k], y[k]), xytext=(6, -7), textcoords="offset points", ha="left",
                fontsize=FS_ANN, color=TEXT, zorder=9, bbox=BOX)
    k = ids.index("voronoi_foam")
    ax.annotate(st.label("voronoi_foam"), (x[k], y[k]), xytext=(0.01, 3.1), textcoords="data", ha="left",
                va="center", fontsize=FS_ANN, color=st.color("voronoi_foam"), zorder=9, bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=st.color("voronoi_foam"), lw=0.4, shrinkA=1, shrinkB=2))
    ax.annotate("5 regular lattices", (0.004, 0.0), xytext=(0.08, 0.13), textcoords="data", fontsize=FS_ANN,
                color=TEXT, va="center", ha="left", zorder=9, bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.4, shrinkA=1, shrinkB=2))
    ax.text(0.125, 0.45, "random Voronoi foams", fontsize=FS_BODY, color=TEXT, fontweight="bold", ha="left",
            va="center", zorder=8, bbox=BOX)
    ax.text(0.67, 1.25, "random bimodal foams", fontsize=FS_BODY, color=TEXT, fontweight="bold", ha="left",
            va="center", zorder=8, bbox=BOX)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_yticks([0, 1, 10])
    ax.set_yticklabels(["0", "1", "10"])
    ax.set_ylim(-0.12, 45)
    ax.set_xlim(-0.03, 1.45)
    ax.set_xlabel("pore-size polydispersity (CV of pore diameter)", fontsize=FS_BODY, labelpad=2)
    ax.set_ylabel(r"topological disorder $\mu_2$", fontsize=FS_BODY, labelpad=2)
    ax.tick_params(labelsize=FS_TICK, length=2.5, pad=1.5)
    ax.grid(True, color=M.RULE, lw=0.5, zorder=0)
    ax.set_title("cell topology", fontsize=FS_TITLE, color=TEXT, loc="left", pad=3)
    return st.save_panel(fig, fig_name, "topology")


# ------------------------------------------------------------------ blind raters and vision-language model
SEQ = LinearSegmentedColormap.from_list("seq_navy", ["#ffffff", NAVY])   # shade = share of the row
EMPTY = "#f5f3ef"


def qwen_rows():
    """vision-language answers: the 12 CRAX designs pooled, the six random families (8 each), the seven motifs"""
    R = M.vlm_rows()
    crax = [r for r in R if r["group"] == "design" and not r["id"].startswith("simp_")]
    rnd = [r for r in R if r["group"] == "random"]
    mot = [r for r in R if r["group"] == "motif"]
    assert (len(crax), len(rnd), len(mot)) == (12, 48, 7), (len(crax), len(rnd), len(mot))
    fam = lambda f: [r for r in rnd if r["family"] == f]
    lab = fam("labyrinth") + fam("stretched_labyrinth")
    co = "computer-optimized design"
    chk = dict(cuttle_lab=(sum(r["bio"] == "cuttlebone" for r in lab), len(lab)),
               opt_crax=(sum(r["origin"] == co for r in crax), 12), opt_rnd=(sum(r["origin"] == co for r in rnd), 48),
               opt_mot=(sum(r["origin"] == co for r in mot), 7),
               random_any=(sum(r["origin"] == "random computer-generated pattern" for r in R), len(R)),
               spongy_bf=(sum("spongy bone" in r["natural"].lower() for r in fam("bimodal_foam")), 8),
               spongy_crax=(sum("spongy bone" in r["natural"].lower() for r in crax), 12))
    assert chk["cuttle_lab"] == (16, 16) and chk["opt_crax"] == (9, 12) and chk["opt_rnd"] == (31, 48) \
        and chk["opt_mot"] == (2, 7) and chk["spongy_bf"] == (6, 8) and chk["spongy_crax"] == (6, 12), chk
    M.claim("qwen_grid", "Qwen2-VL-7B forced choice: cuttlebone for random + stretched labyrinths; computer-optimized "
            "for CRAX / random / motifs; 'random computer-generated' never chosen (all 69 images)",
            f"{chk['cuttle_lab'][0]}/16; {chk['opt_crax'][0]}/12, {chk['opt_rnd'][0]}/48, {chk['opt_mot'][0]}/7; "
            f"{chk['random_any'][0]}/{chk['random_any'][1]}", "analysis/morphology/results/vlm_table.csv")
    rows = [("12 CRAX designs (pooled)", crax, "crax", TEXT)]
    rows += [(M.FAM_NAME[f], fam(f), f, TEXT) for f in M.FAMS]
    rows += [("canonical motifs", mot, "motif", TEXT)]
    return rows


def panel_raters(fig_name, L, by):
    """SI Fig. S17c (blind raters) and S17d (vision-language model) as one table: answer counts per population,
    shade = share of the row. No panel letters (the composer places them). Returns (pdf, depth in pt below the
    top of the band above the vision-language block, total height in pt): the composer splits the table there."""
    fam_rows = lambda f: [r for r in L if r["family"] == f]
    wo, wu, wulv = "crax_womega", "crax_wu", "crax_wu_lv"
    rows = [(st.label(wo), by[wo], "crax", st.color(wo)), (st.label(wu), by[wu], "crax", st.color(wu)),
            (st.label(wulv), by[wulv], "crax", st.color(wulv)),
            (st.label(wo) + ", re-optimized (SI)", by["crax_womega_certification_steps"], "si", st.color(wo)),
            (st.label(wu) + ", re-optimized (SI)", by["crax_wu_certification_steps"], "si", st.color(wu)),
            ("2 designs at $\\ell_{ch}/L$ = 0.10 (SI)", by["crax_mwomega"] + by["crax_mpomega_0p6"], "si", TEXT)]
    rows += [(M.FAM_NAME[f], fam_rows(f), f, TEXT) for f in M.FAMS]
    rows += [("canonical motifs", [r for r in L if r["pop"] == "motif"], "motif", TEXT)]
    NR = len(rows)                                                    # rater rows; vision-language rows follow
    rows += qwen_rows()
    cols = M.BIO_COLS + M.ORIG_COLS
    key = ["bio"] * len(M.BIO_COLS) + ["origin"] * len(M.ORIG_COLS)
    W, rh, gap = FULL_W, 0.122, 0.055
    x0, cw, og = 2.10, 0.322, 0.24
    nrow = len(rows)
    QH = 0.33                                                         # band above the model block: rule + title
    GAPS_AT = {3: gap, 6: gap, 12: gap, NR: QH, NR + 1: gap, NR + 7: gap}
    hrows = nrow * rh + sum(GAPS_AT.values())
    y_rows0 = 0.06
    H = y_rows0 + hrows + 0.62 + 0.30
    fig = plt.figure(figsize=(W, H))
    B = st.Box(fig)
    xcol = lambda c, k: x0 + (c + (og / cw if k == "origin" else 0)) * cw
    ytop = y_rows0 + hrows
    for c, ((val, lab), k) in enumerate(zip(cols, key)):
        B.text(xcol(c, k) + cw * 0.38, ytop + 0.05, lab, rotation=35, ha="left", va="bottom", fontsize=FS_BODY,
               color=TEXT, rotation_mode="anchor")
    nb = len(M.BIO_COLS)
    B.hline(0.0, W, H - 0.008, color=M.RULE, lw=0.7)
    B.text(x0 + nb * cw / 2, H - 0.07, "closest load-bearing biological structure", ha="center", va="top",
           fontsize=FS_TITLE, color=TEXT)
    B.text(xcol(nb, "origin") + 2 * cw, H - 0.07, "most likely origin", ha="center", va="top", fontsize=FS_TITLE,
           color=TEXT)
    y = ytop
    counts = {}
    y_split = None
    for r, (lab, rs, kind, tc) in enumerate(rows):
        y -= rh + GAPS_AT.get(r, 0)
        if r == NR:                                                   # vision-language block header
            yb = y + rh + QH
            B.hline(0.0, W, yb - 0.06, color=M.RULE, lw=0.7)
            B.text(0.26, yb - 0.125, "Qwen2-VL-7B (open-weight vision–language model): one answer per image, "
                   "majority of three option orders", ha="left", va="top", fontsize=FS_TITLE, color=TEXT)
            y_split = yb                                              # from the bottom (in)
        n = len(rs)
        B.text(x0 - 0.10, y + rh / 2, lab, ha="right", va="center", fontsize=FS_BODY, color=tc,
               fontweight="bold" if kind == "crax" else "normal")
        if kind in FAM_COL:
            B.marker(x0 - 0.05, y + rh / 2, marker="o", ms=3.6, mfc="white" if FAM_OPEN[kind] else FAM_COL[kind],
                     mec=FAM_COL[kind], mew=0.8)
        cnt = {}
        for c, ((val, _), k) in enumerate(zip(cols, key)):
            m = sum(rr[k] == val for rr in rs)
            share = m / n
            xc = xcol(c, k)
            fig.patches.append(plt.Rectangle((xc / W, y / H), (cw - 0.02) / W, (rh - 0.016) / H,
                                             transform=fig.transFigure, edgecolor="none",
                                             facecolor=SEQ(0.10 + 0.90 * share) if m else EMPTY))
            if m:
                B.text(xc + (cw - 0.02) / 2, y + (rh - 0.016) / 2, str(m), ha="center", va="center",
                       fontsize=FS_SMALL + 0.5, color="white" if share > 0.5 else TEXT)
            cnt[val] = m
        B.text(xcol(len(cols), "origin") + 0.03, y + rh / 2, f"of {n}", ha="left", va="center",
               fontsize=FS_SMALL + 0.5, color=TEXT)
        counts[("Qwen: " if r >= NR else "") + lab.replace("$\\ell_{ch}/L$", "l_ch/L")] = dict(n=n, **cnt)
    kb = [c for c in M.CLAIMS if c["id"] == "kappa"][0]["value"]
    k_bio, k_or = (v.strip() for v in kb.split("/"))
    B.text(0.03, ytop + 0.05, f"Fleiss κ (3 raters × 36 images):\nbiological match {k_bio}, origin {k_or}\n"
           "numbers, answers; shade, share of row", fontsize=FS_BODY, color=TEXT, va="bottom", linespacing=1.15)
    for lab, cnt in counts.items():
        M.claim(f"panel_c_{lab}", f"answer counts for '{lab}' (biological match / origin; n answers)",
                "; ".join(f"{k} {v}" for k, v in cnt.items() if v), "rater_answers.csv / vlm_table.csv")
    st.check_bounds(fig, "raters")
    return st.save_panel(fig, fig_name, "raters"), (H - y_split) * 72, H * 72


# ------------------------------------------------------------------ claims
def check_claims(prefixes):
    """quoted numbers against data/reference_numbers/fig5_motifs_claims.csv (ids with these prefixes)"""
    ref = {r["id"]: r["value"] for r in M.read_csv(st.DATA / "reference_numbers" / "fig5_motifs_claims.csv")}
    mine = {c["id"]: c["value"] for c in M.CLAIMS}
    ids = [k for k in mine if k.startswith(prefixes)]
    diff = [k for k in ids if k in ref and ref[k] != mine[k]]
    missing = [k for k in ids if k not in ref]
    print(f"claims vs data/reference_numbers/fig5_motifs_claims.csv: {len(ids) - len(diff) - len(missing)} equal, "
          f"differ {diff}, not in the reference {missing}")


def write_claims(name):
    st.OUT.mkdir(parents=True, exist_ok=True)
    with open(st.OUT / f"{name}_claims.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "claim", "value", "source", "check"])
        w.writeheader()
        w.writerows(M.CLAIMS)


# ------------------------------------------------------------------ page composer (pt, top-left origin)
def compose_pt(name, items, size_pt, letters=(), png_dpi=300):
    """place panel PDFs on one page (vector) and their PNGs on one png_dpi image.

    items: [(panel_pdf, x, y, clip, scale)]: (x, y) = page position (pt, from the top-left corner of the page) of the
    top-left corner of the placed region; clip = (x0, y0, x1, y1) region of the panel (pt, from its top-left corner),
    None = the whole panel; scale = print scale of the panel (1 = native size).
    letters: [(ch, x, y)]: bold panel letters (style.LETTER) with their baseline at y (pt from the top)."""
    from pypdf import PdfReader, PdfWriter, PageObject, Transformation
    from pypdf.generic import RectangleObject
    from PIL import Image
    Wp, Hp = size_pt
    page = PageObject.create_blank_page(width=Wp, height=Hp)
    k = png_dpi / 72
    canvas = Image.new("RGB", (int(round(Wp * k)), int(round(Hp * k))), "white")
    for pdf, x, y, clip, s in items:
        src = PdfReader(str(pdf)).pages[0]
        w, h = float(src.mediabox.width), float(src.mediabox.height)
        x0, y0, x1, y1 = clip or (0.0, 0.0, w, h)
        src.cropbox = RectangleObject((x0, h - y1, x1, h - y0))
        page.merge_transformed_page(src, Transformation().scale(s, s).translate(x - x0 * s, Hp - y - (h - y0) * s))
        im = Image.open(str(pdf).replace(".pdf", ".png")).convert("RGB")
        kx, ky = im.width / w, im.height / h                           # px per pt of the panel png
        im = im.crop((round(x0 * kx), round(y0 * ky), round(x1 * kx), round(y1 * ky)))
        if abs(s * k / kx - 1) > 1e-6:
            im = im.resize((round(im.width * s * k / kx), round(im.height * s * k / ky)), Image.LANCZOS)
        canvas.paste(im, (int(round(x * k)), int(round(y * k))))
    if letters:
        fig = plt.figure(figsize=(Wp * PT, Hp * PT))
        fig.patch.set_alpha(0)
        for ch, x, y in letters:
            fig.text(x / Wp, 1 - y / Hp, ch, fontsize=st.LETTER, fontweight="bold", color=TEXT, va="baseline",
                     ha="left")
        tmp = st.PANELS / name
        tmp.mkdir(parents=True, exist_ok=True)
        fig.savefig(tmp / "letters.pdf", transparent=True)
        fig.savefig(tmp / "letters.png", dpi=png_dpi, transparent=True)
        plt.close(fig)
        page.merge_page(PdfReader(str(tmp / "letters.pdf")).pages[0])
        ov = Image.open(tmp / "letters.png").convert("RGBA")
        canvas.paste(ov, (0, 0), ov)
    st.OUT.mkdir(parents=True, exist_ok=True)
    wr = PdfWriter()
    wr.add_page(page)
    wr.compress_identical_objects()
    with open(st.OUT / f"{name}.pdf", "wb") as fh:
        wr.write(fh)
    canvas.save(st.OUT / f"{name}.png", dpi=(png_dpi, png_dpi))
    print("wrote", (st.OUT / name).relative_to(st.REPO), f"({Wp / 72 / st.CM:.2f} x {Hp / 72 / st.CM:.2f} cm)",
          flush=True)
    return st.OUT / f"{name}.pdf"


if __name__ == "__main__":                                            # make_all.py lists this name: draw main Fig. 5
    import fig5_motifs_failure
    fig5_motifs_failure.main()
