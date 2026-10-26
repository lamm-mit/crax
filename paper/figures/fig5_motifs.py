#!/usr/bin/env python3
"""Fig. 5, the CRAX designs arrive at the closed-cell foam class without a template: (a) each main-text design beside
its nearest random structure, the DINOv2 image embedding and the distance to the nearest canonical motif against 240
random structures, (b) pore-size polydispersity against topological disorder and the strut-thickness fingerprint,
(c) blind-rater answers, (d) answers of an open-weight vision-language model.

Data: analysis/morphology/results/ (library, descriptors, descriptor classes and fingerprints, motif distances, rater
answers, vision-language table) and data/morphology/embeddings.npz, read through morphology.py. Nothing is
re-embedded or re-rated.

Output: out/fig5_motifs.pdf / .png; quoted numbers in out/fig5_motifs_claims.csv.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import morphology as M
import style as st

NAME = "fig5_motifs"
FS_BODY, FS_SMALL, FS_TICK, FS_TITLE = st.BODY, st.SMALL, st.BODY, st.TITLE
FULL_W, MUTE, NAVY, SOFT, TEXT = st.FULL_W, st.MUTE, st.NAVY, st.SOFT, st.TEXT
FS_ANN = 7.5                                                          # dense in-plot annotations
BOX = dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.75)   # legibility over the point clouds
XSTRIP, WSTRIP = 4.98, 1.90                                           # strip axes (both panels)
FAM_COL, FAM_OPEN, TRIO = M.FAM_COL, M.FAM_OPEN, M.TRIO
OTHER_CRAX = MUTE                                                     # CRAX SI designs without a palette colour
OTHER_MOTIF = SOFT                                                    # motifs without a palette colour (open)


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


def strip_rows(fig, ax, rows, xlab, xlim, width_in, ref_line=None):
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


def legend_row(B, y, h):
    lg = B.ax(0.17, y, FULL_W - 0.17, h)
    lg.axis("off")
    hs, labs = [], []
    for f in M.FAMS:                                                  # columns 1-2: random families
        hs.append(Line2D([], [], ls="", marker="o", ms=4.4, mfc="white" if FAM_OPEN[f] else FAM_COL[f],
                         mec=FAM_COL[f], mew=0.8))
        labs.append(M.FAM_NAME[f])
    dot = lambda c, ms=4.6: Line2D([], [], ls="", marker="o", ms=ms, mfc=c, mec="white", mew=0.5)
    for i in TRIO:                                                    # column 3
        hs.append(dot(st.color(i), 5.4))
        labs.append(st.label(i))
    hs += [dot(st.color("crax_mwomega")), dot(OTHER_CRAX, 3.6), dot(st.color("simp_komega"))]
    labs += [st.label("crax_mwomega"), "other CRAX (SI)", st.label("simp_komega")]
    hs += [dot(st.color("simp_ku")), dot(st.color("running_bond")), dot(st.color("squashed_honeycomb"))]
    labs += [st.label("simp_ku"), st.label("running_bond"), st.label("squashed_honeycomb")]
    hs += [dot(st.color("regular_hexagon")), dot(st.color("voronoi_foam")),
           Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=OTHER_MOTIF, mew=0.9)]
    labs += [st.label("regular_hexagon"), st.label("voronoi_foam"), "other motifs"]
    leg = lg.legend(hs, labs, ncol=6, loc="center left", bbox_to_anchor=(0.0, 0.5), frameon=False, fontsize=FS_BODY,
                    handletextpad=0.15, columnspacing=0.55, borderaxespad=0, labelspacing=0.22, handlelength=0.9)
    for t, lab in zip(leg.get_texts(), labs):
        t.set_color(st.color(lab) if in_palette(lab) else TEXT)
    return leg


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
    ax.text(0.5, -0.04, label, transform=ax.transAxes, ha="center", va="top", fontsize=FS_ANN, color=color)


EX_H = 0.80                                                           # height of the example-thumbnail row (in)
EX_NAMES = {"lloyd_voronoi": "random\nVoronoi foams", "bimodal_foam": "random\nbimodal foams",
            "jittered_running_bond": "jittered\nrunning bond", "labyrinth": "random\nlabyrinths",
            "stretched_labyrinth": "stretched\nlabyrinths", "strut_network": "random strut\nnetworks"}
EX_MOTIFS = [("glass_sponge", "glass sponge"), ("hierarchical", "hierarchical"), ("triangulated", "triangulated")]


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
        M.claim(f"example_{f}", f"example thumbnail for '{M.FAM_NAME[f]}' (panel a, top row)",
                f"{ids[j]} (params {meta[j]['params']})", "data/morphology/embeddings.npz + library.csv")
    return out


def example_row(B, lib, rep_ids, ytop):
    nav_map = LinearSegmentedColormap.from_list("nav", ["#ffffff", NAVY])
    items = [(rep_ids[f], EX_NAMES[f], f) for f in M.FAMS] + [(i, nm, "motif") for i, nm in EX_MOTIFS]
    te, x0 = 0.46, 0.17
    pitch = (FULL_W - x0 - te - 0.20) / (len(items) - 1)
    rend = B.fig.canvas.get_renderer()
    for c, (i, nm, f) in enumerate(items):
        x = x0 + c * pitch
        a = B.ax(x, ytop - te, te, te)
        thumb(a, lib["img__" + i], nav_map, "")
        B.text(x + te / 2 + 0.05, ytop - te - 0.03, nm, fontsize=FS_ANN, color=TEXT, ha="center", va="top",
               linespacing=1.0)
        w1 = B.text(0, 0, nm.split("\n")[0], fontsize=FS_ANN)
        ww = w1.get_window_extent(rend).width / B.fig.dpi
        w1.remove()
        xm, ym = x + te / 2 + 0.05 - ww / 2 - 0.07, ytop - te - 0.03 - 0.055
        if f == "motif":
            B.marker(xm, ym, marker="o", ms=4.0, mfc="white", mec=OTHER_MOTIF, mew=0.9)
        else:
            B.marker(xm, ym, marker="o", ms=4.2, mfc="white" if FAM_OPEN[f] else FAM_COL[f], mec=FAM_COL[f], mew=0.8)


def panel_a(meta, ids, E, emb, lib):
    grp = np.array([m["group"] for m in meta])
    fam = np.array([m["family"] for m in meta])
    Hb = 2.74
    H = Hb + EX_H
    fig = plt.figure(figsize=(FULL_W, H))
    B = st.Box(fig)
    legend_row(B, H - 0.46, 0.46)
    fig.canvas.draw()
    example_row(B, lib, representatives(meta, ids, E), H - 0.52)
    soft_map = LinearSegmentedColormap.from_list("soft", ["#ffffff", SOFT])
    nav_map = LinearSegmentedColormap.from_list("nav", ["#ffffff", NAVY])
    ts, gap, x0 = 0.40, 0.30, 0.13
    ytop = Hb - 0.70 - ts
    B.text(x0 + ts / 2, Hb - 0.60, "CRAX", fontsize=FS_BODY, color=TEXT, ha="center", va="center")
    B.text(x0 + 1.5 * ts + gap, Hb - 0.60, "nearest random", fontsize=FS_BODY, color=TEXT, ha="center", va="center")
    short = {"bimodal_foam": "random\nbimodal foams", "lloyd_voronoi": "random\nVoronoi foams"}
    for r, i in enumerate(TRIO):
        y = ytop - r * 0.65
        a1, a2 = B.ax(x0, y, ts, ts), B.ax(x0 + ts + gap, y, ts, ts)
        nn = emb["dino"]["nearest_random"][i]
        thumb(a1, lib["img__" + i], nav_map, st.label(i), color=st.color(i))
        thumb(a2, lib["img__" + nn], soft_map, short[fam[ids.index(nn)]])
    # DINOv2 map: PCA fitted on the random structures + motifs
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
    ax2 = B.ax(XSTRIP, ya0, WSTRIP, ya1 - ya0)
    strip_rows(fig, ax2, strip_data(meta, ids, emb["dino"]["score"]),
               "distance to nearest motif (1 = motif spacing)", (0, 3.5), WSTRIP, ref_line=1.0)
    ax2.set_title("same score for 240 random structures", fontsize=FS_TITLE, color=TEXT, loc="left", pad=3,
                  x=-(XSTRIP - 3.80) / WSTRIP)
    B.letter("a")
    st.check_bounds(fig, "a")
    return st.save_panel(fig, NAME, "a")


def panel_b(meta, ids, cols):
    fam = np.array([m["family"] for m in meta])
    H = 1.88
    fig = plt.figure(figsize=(FULL_W, H))
    B = st.Box(fig)
    ya0, ya1 = 0.36, H - 0.24
    ax = B.ax(0.52, ya0, 3.30, ya1 - ya0)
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
    ax2 = B.ax(XSTRIP, ya0, WSTRIP, ya1 - ya0)
    strip_rows(fig, ax2, strip_data(meta, ids, cols["strut"]), "strut-thickness CV (between struts)", (0, 0.8),
               WSTRIP)
    ax2.set_title("strut-thickness fingerprint", fontsize=FS_TITLE, color=TEXT, loc="left", pad=3,
                  x=-(XSTRIP - 3.80) / WSTRIP)
    B.letter("b")
    st.check_bounds(fig, "b")
    return st.save_panel(fig, NAME, "b")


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


def panel_c(L, by):
    """blind raters (c) and the vision-language model (d): answer counts per population; shade = share of the row"""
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
    QH = 0.33                                                         # band above panel d: rule, letter + title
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
    for r, (lab, rs, kind, tc) in enumerate(rows):
        y -= rh + GAPS_AT.get(r, 0)
        if r == NR:                                                   # panel d header
            yb = y + rh + QH
            B.hline(0.0, W, yb - 0.06, color=M.RULE, lw=0.7)
            B.text(0.26, yb - 0.125, "Qwen2-VL-7B (open-weight vision–language model): one answer per image, "
                   "majority of three option orders", ha="left", va="top", fontsize=FS_TITLE, color=TEXT)
            B.letter("d", ytop=yb - 0.09)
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
    B.letter("c", ytop=H - 0.06)
    st.check_bounds(fig, "c")
    return st.save_panel(fig, NAME, "c")


def check_claims():
    """panel-c counts against data/reference_numbers/fig5_motifs_claims.csv"""
    ref = {r["id"]: r["value"] for r in M.read_csv(st.DATA / "reference_numbers" / "fig5_motifs_claims.csv")}
    mine = {c["id"]: c["value"] for c in M.CLAIMS}
    ids = [k for k in mine if k.startswith(("panel_c_", "kappa", "pca_dino", "qwen_grid", "emb_CRAX", "clip_CRAX"))]
    diff = [k for k in ids if k in ref and ref[k] != mine[k]]
    missing = [k for k in ids if k not in ref]
    print(f"claims vs data/reference_numbers/fig5_motifs_claims.csv: {len(ids) - len(diff) - len(missing)} equal, "
          f"differ {diff}, not in the reference {missing}")


def main():
    st.apply()
    meta, ids, E, desc, lib = M.load()
    emb = M.embedding_numbers(meta, ids, E)
    cols = M.morpho_numbers(meta, ids, desc)
    L, by = M.rater_numbers()
    pa = panel_a(meta, ids, E, emb, lib)
    pb = panel_b(meta, ids, cols)
    pc = panel_c(L, by)
    st.stack(NAME, [[(pa, 0)], [(pb, 0)], [(pc, 0)]], gaps=[0.07, 0.17])
    check_claims()
    st.OUT.mkdir(parents=True, exist_ok=True)
    with open(st.OUT / f"{NAME}_claims.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "claim", "value", "source", "check"])
        w.writeheader()
        w.writerows(M.CLAIMS)


if __name__ == "__main__":
    main()
