"""Shared definitions of the morphology and blind-rating study (SI Section "Morphology and blind-rating instruments").

Everything the numbered scripts have in common lives here: folder layout, the public identifiers and display names of
the 24 designs and canonical motifs, the six families of random structures, the image render used by every image
instrument, and the standardized descriptor space used for distances.

Structure groups (column `group` of library.csv):
  design   the 12 CRAX designs and the 2 SIMP baselines (column `sub`: CRAX or SIMP)
  twin     the three main-text designs binarized at physical density 0.5 instead of by the support rule; used only as a
           sanity check (a twin must sit on its parent) and left out of every pool and statistic
  motif    the seven canonical motifs (`sub`: bio-inspired, or engineering for the triangulated lattice)
  random   240 random structures at solid fraction 0.350, 40 per family (`sub` and `family`: the family key)
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data" / "morphology"          # stored inputs (design cells, model outputs); see data/README.md
RESULTS = HERE / "results"                   # outputs of the scripts in this folder
PROVENANCE = HERE / "provenance"             # verbatim rater prompts, answers, preparation scripts and keys

SEED = 20261003                              # numpy default_rng seed of the random structures; also the seed of the
#                                              rater selection and of the VLM option orders (Python random.Random)
PHI = 0.35                                   # target solid fraction
N = 100                                      # elements per cell edge

# (public id, display name, group, sub), in library order (the order matters: it fixes the row order of every table)
DESIGNS = [
    ("crax_womega", "CRAX-WΩ", "design", "CRAX"),
    ("crax_wu", "CRAX-WU", "design", "CRAX"),
    ("crax_wu_lv", "CRAX-WU-LV", "design", "CRAX"),
    ("crax_womega_certification_steps", "CRAX-WΩ re-optimized", "design", "CRAX"),
    ("crax_wu_certification_steps", "CRAX-WU re-optimized", "design", "CRAX"),
    ("crax_mwomega", "CRAX-MWΩ", "design", "CRAX"),
    ("crax_mpomega", "CRAX-MPΩ", "design", "CRAX"),
    ("crax_mwomega_0p6", "CRAX-MWΩ_0.6", "design", "CRAX"),
    ("crax_mpomega_0p6", "CRAX-MPΩ_0.6", "design", "CRAX"),
    ("warm_start_beta16", "warm start β₀ = 16", "design", "CRAX"),
    ("warm_start_beta8", "warm start β₀ = 8", "design", "CRAX"),
    ("warm_start_beta4", "warm start β₀ = 4", "design", "CRAX"),
    ("simp_komega", "SIMP-KΩ", "design", "SIMP"),
    ("simp_ku", "SIMP-KU", "design", "SIMP"),
    ("crax_womega_threshold05", "CRAX-WΩ threshold 0.5", "twin", "binarization"),
    ("crax_wu_threshold05", "CRAX-WU threshold 0.5", "twin", "binarization"),
    ("crax_wu_lv_threshold05", "CRAX-WU-LV threshold 0.5", "twin", "binarization"),
    ("running_bond", "running bond", "motif", "bio-inspired"),
    ("squashed_honeycomb", "squashed honeycomb", "motif", "bio-inspired"),
    ("regular_hexagon", "regular hexagon", "motif", "bio-inspired"),
    ("voronoi_foam", "Voronoi foam", "motif", "bio-inspired"),
    ("glass_sponge", "glass sponge", "motif", "bio-inspired"),
    ("hierarchical", "hierarchical", "motif", "bio-inspired"),
    ("triangulated", "triangulated", "motif", "engineering"),
]
MAIN_TEXT = ["crax_womega", "crax_wu", "crax_wu_lv"]
TWINS = [("crax_womega", "crax_womega_threshold05"), ("crax_wu", "crax_wu_threshold05"),
         ("crax_wu_lv", "crax_wu_lv_threshold05")]
# the six canonical motifs of the motif-distance score (the triangulated engineering reference is excluded)
SCORE_MOTIFS = ["running_bond", "squashed_honeycomb", "regular_hexagon", "voronoi_foam", "glass_sponge", "hierarchical"]

# random families, in generation order (the order is part of the seeded draw)
FAMILIES = ["lloyd_voronoi", "bimodal_foam", "labyrinth", "stretched_labyrinth", "jittered_running_bond", "strut_network"]
FAMILY_NAME = {"lloyd_voronoi": "Voronoi foam (Lloyd iterations)", "bimodal_foam": "bimodal power-diagram foam",
               "labyrinth": "isotropic labyrinth (GRF band)", "stretched_labyrinth": "stretched labyrinth (anisotropic GRF band)",
               "jittered_running_bond": "jittered running bond", "strut_network": "random strut network (Mikado)"}
FAMILY_LABEL = {"lloyd_voronoi": "Voronoi foams", "bimodal_foam": "bimodal foams", "labyrinth": "labyrinths",
                "stretched_labyrinth": "stretched labyrinths", "jittered_running_bond": "jittered running bond",
                "strut_network": "random strut networks"}

# the 21 size-free descriptors that enter distances: (column, label, transform before standardization)
SHAPE = [("pore_d_cv", "pore polydispersity", None), ("pore_bimodality", "pore bimodality (Sarle)", None),
         ("mu2", "topological disorder mu2", "log1p"), ("n_mean", "neighbors per pore <n>", None),
         ("lewis_r", "Lewis-law correlation", None), ("pore_elong", "pore elongation", "log"),
         ("pore_circ", "pore circularity", None), ("pore_align", "pore-axis alignment", None),
         ("void_percolating_frac", "percolating-void share", None), ("z_mean", "junction degree <z>", None),
         ("z3_frac", "three-fold share", None), ("dangling_frac", "dangling-end share", None),
         ("strut_t_cv", "strut-thickness CV", None), ("junction_strut_t_ratio", "junction-to-strut thickness", "log"),
         ("slenderness", "slenderness", "log"), ("s2_dip", "S2 anticorrelation dip", None),
         ("s2_aniso", "S2 anisotropy", "log"), ("fabric_DA", "interface fabric anisotropy", "log"),
         ("q2", "orientational order q2", None), ("q4", "orientational order q4", None), ("q6", "orientational order q6", None)]
# size descriptors: computed and reported, never used in distances
SIZE = [("n_pores", "pores per cell"), ("pore_d_mean", "mean pore diameter (elements)"),
        ("xi", "correlation length (elements)"), ("strut_t_mean", "mean strut thickness (elements)")]


def render(img, px=224):
    """The image every instrument sees: 2 x 2 cells, dark = solid, area-averaged (Lanczos) to px x px pixels.
    The rectangular hexagon cell (173 x 100) is tiled 3 x 2 and cropped to a square two cells wide."""
    from PIL import Image
    ny, nx = img.shape
    t = np.tile(img, (2 if ny == nx else 3, 2)).astype(np.float32)
    t = t[:2 * nx, :2 * nx] if ny != nx else t
    a = (1.0 - t) * 255.0
    return Image.fromarray(a.astype(np.uint8)).resize((px, px), Image.LANCZOS)


def dihedral(img):
    """The eight dihedral transforms of a PIL image (the image embeddings average over them)."""
    from PIL import Image
    for k in range(4):
        r = img.rotate(90 * k); yield r; yield r.transpose(Image.FLIP_LEFT_RIGHT)


def read_meta(results=RESULTS):
    """library.csv as a list of dicts, in library order."""
    with open(Path(results) / "library.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_library(results=RESULTS):
    """(metadata rows, {id: boolean cell})."""
    meta = read_meta(results)
    z = np.load(Path(results) / "library.npz")
    assert list(z["ids"]) == [m["id"] for m in meta], "library.npz and library.csv disagree"
    return meta, {m["id"]: z[f"img__{m['id']}"] for m in meta}


def load_descriptor_space(results=RESULTS):
    """The standardized descriptor space of the morphometric distances.

    Returns (d, Z, pool): d = descriptors.csv as a DataFrame (plus the derived dangling-end share), Z = the 21 size-free
    descriptors after the log transforms of SHAPE, robust-standardized by the median and interquartile range over the
    reference pool (random structures + motifs; designs and twins excluded so they cannot shape their own yardstick),
    with missing values set to the pool median (z = 0); pool = boolean mask of the reference pool."""
    import pandas as pd
    d = pd.read_csv(Path(results) / "descriptors.csv", keep_default_na=False, na_values=["nan", ""])
    d["dangling_frac"] = d["dangling_per_cell"] / (d["dangling_per_cell"] + d["junctions_per_cell"]).replace(0, np.nan)
    X = pd.DataFrame(index=d.index)
    for c, _, tr in SHAPE:
        v = d[c].astype(float)
        X[c] = np.log1p(v) if tr == "log1p" else (np.log(v.clip(lower=1e-6)) if tr == "log" else v)
    pool = d["group"].isin(["random", "motif"])
    med = X[pool].median()
    iqr = (X[pool].quantile(0.75) - X[pool].quantile(0.25)).replace(0, 1.0)
    Z = ((X - med) / iqr).fillna(0.0)
    return d, Z, pool
