# Morphology and blind-rating study

Code and records behind main-text Fig. 5a-c ("Motif classes without a template"), SI Figs. S17-S19 and SI Section
S17, "Morphology and blind-rating instruments". The study compares the CRAX designs with seven canonical motifs and
with 240 random structures at the same solid fraction, using morphometric descriptors, two image embeddings, three
blind raters and a vision-language model. Everything is computed from stored binary cells; there are no new simulations.

## Requirements

CPU steps (1, 2, 3, 5, 6, 7 tabulate, checks): Python >= 3.10 with numpy, scipy, scikit-image, pandas and
Pillow (verified with Python 3.10.18, numpy 2.2.6, scipy 1.15.3, scikit-image 0.25.2, pandas 2.2.3,
Pillow 11.1.0). Optional steps: PyTorch and `open_clip_torch` for step 4 (embeddings) and step 8 (joint space);
`transformers` and a GPU with about 16 GB for `07_vlm_naming.py run`. Model weights are downloaded by torch hub,
OpenCLIP and Hugging Face on first use; the stored outputs of these models are in `data/morphology/`, so the paper's
numbers can be reproduced on a CPU without them.

## Inputs

| File | What it is |
|---|---|
| `designs/<id>/` | 18 of the 24 design and motif cells (`design.npy` or `unbinarized_physical_density.npy`, `metadata.json`; layout in `data/README.md`). Step 1 binarizes each by the rule in its metadata: support-rule designs `design.npy > 0.5` (already binary); half-density designs (re-optimized, printed-resin and warm-started runs) `unbinarized_physical_density.npy > 0.5`, because for CRAX-MWΩ, CRAX-MPΩ, CRAX-MWΩ_0.6 and CRAX-MPΩ_0.6 `design.npy` holds the raw design variables, whose `> 0.5` cut is not the cell |
| `data/morphology/additional_cells.npz` | The six cells that `designs/` does not hold: the three binarization twins and the glass sponge, hierarchical and triangulated motifs (one boolean array per id) |
| `data/morphology/embeddings.npz` | Stored DINOv2 and CLIP embeddings of the 264 renders (output of step 4 in the original run) |
| `data/morphology/vlm_answers.json` | Stored raw answers of Qwen2-VL-7B for the 69 images (output of `07_vlm_naming.py run` in the original run) |
| `data/morphology/vlm_table.csv` | The per-image table of the original run; used only to resolve three-way ties (see step 7) |
| `provenance/` | Verbatim rater prompts and answers, preparation scripts and unblinding keys; see `provenance/README.md` |

## Pipeline

Run from the repository root, one step at a time (each takes seconds, except step 4: a few minutes on a CPU):

```bash
python analysis/morphology/01_build_library.py          # library of 264 cells + 224 px renders
python analysis/morphology/02_descriptors.py            # morphometric descriptors
python analysis/morphology/03_descriptor_classes.py     # kNN-7 class, fingerprints, SI descriptor-values table
python analysis/morphology/04_embeddings.py --compare data/morphology/embeddings.npz   # optional (torch)
python analysis/morphology/05_motif_distance.py         # motif-distance scores, Mantel tests (stored embeddings)
python analysis/morphology/06_blind_raters.py prepare   # re-create the rater images, check the key
python analysis/morphology/06_blind_raters.py           # parse, unblind, Fleiss kappa
python analysis/morphology/07_vlm_naming.py             # tabulate the stored VLM answers
python analysis/morphology/08_joint_space.py --compare analysis/morphology/provenance/single_rater_naming/joint_space_original.json   # optional (torch)
python analysis/morphology/09_brittleness_geometry.py   # SI "Geometry and brittleness"
python analysis/morphology/check_paper_numbers.py       # every number the paper quotes from this study
```

| Script | Paper | Inputs | Outputs (`results/`) |
|---|---|---|---|
| `01_build_library.py` | SI "Structures"; SI figure "Structures of the morphology study" | `designs/`, `additional_cells.npz`; random structures from `numpy.random.default_rng(20261003)` | `library.npz`, `library.csv`, `renders/` |
| `02_descriptors.py` (functions in `descriptors.py`) | SI "Morphometric descriptors"; SI table "The 21 size-free morphometric descriptors"; Fig. 5c | `library.npz` | `descriptors.csv` |
| `03_descriptor_classes.py` | SI "Morphometric descriptors" (class vote, fingerprints, nine of twelve designs); SI table "Morphometric descriptors of the three main-text designs against random foams"; SI Fig. S17b | `descriptors.csv` | `descriptor_classes.csv`, `descriptor_fingerprints.csv`, `descriptor_values_table.csv`, `descriptor_summary.json` |
| `04_embeddings.py` (optional) | SI "Image embeddings" | `renders/` | `embeddings.npz` (not versioned; the stored copy is `data/morphology/embeddings.npz`) |
| `05_motif_distance.py` | SI "Image embeddings" (D_ref, twins, Mantel); SI table "Motif-distance scores with random controls"; SI Fig. S17a (Fig. 5b draws the same stored embeddings) | `data/morphology/embeddings.npz`, `descriptors.csv` | `motif_distance_table.csv`, `motif_distance_summary.json` |
| `06_blind_raters.py` | SI "Blind raters" (prompt, Fleiss kappa 0.70 / 0.61); SI table "Blind-rater answers for the SIMP baselines and the motifs"; SI Fig. S17c | `provenance/blind_raters/`, `library.npz` | `rater_answers.csv`, `rater_summary.json`, `rater_table.csv`; `prepare`: `rater_images/`, `rater_key.json` |
| `07_vlm_naming.py` | SI "Vision-language naming study"; SI Fig. S17d | `data/morphology/vlm_answers.json` (`run`: `renders/`, GPU) | `vlm_table.csv`, `vlm_summary.json` (`run`: `vlm_answers.json`) |
| `08_joint_space.py` (optional) | SI "Joint image-text space" and its figure | `provenance/single_rater_naming/`, `renders/` | `joint_space.json` (not versioned) |
| `09_brittleness_geometry.py` | SI paragraph "Geometry and brittleness" (pores, pore size, wall thickness at l_ch/L = 1.64 and 0.10); main-text Discussion | `results/library.npz`, `designs/crax_womega_seed200{1,2,3}/` | `results/brittleness_geometry.csv` |
| `check_paper_numbers.py` | all of the above | `results/` | pass/fail per quoted number |

`study.py` holds what the scripts share: paths, public identifiers and names, the random families, the render used by
every image instrument (2 x 2 cells, dark = solid, 224 px) and the standardized descriptor space (21 size-free
descriptors, log transforms, median / IQR standardization over the 240 random structures and the 7 motifs).

The figure scripts of Fig. 5, of SI Fig. S17 and of the SI figures "Structures of the morphology study" and "Joint
image-text space" (in `paper/figures/`) read `library.csv`, `library.npz`, `descriptors.csv`, `descriptor_classes.csv`,
`descriptor_fingerprints.csv`, `motif_distance_table.csv`, `motif_distance_summary.json`, `rater_answers.csv`,
`rater_summary.json`, `vlm_table.csv`, `data/morphology/embeddings.npz` and, for the joint-space figure,
`provenance/single_rater_naming/joint_space_original.json` and `descriptions_reconstructed.json`.

## Seeds and orders

All draws are seeded and the orders are part of the result: random structures `numpy.random.default_rng(20261003)` drawn
in family order (`study.FAMILIES`), 40 per family; tie-breaking noise of the quantile cut `default_rng(0)`; rater
selection `random.Random(20261003)` from structures 8-39 of each family; rater r's image order `random.Random(1000 + r)`;
VLM option orders `random.Random(20261003)`; Mantel permutations `default_rng(0)`; single-rater anonymization
`random.Random(20260826)` on the sorted internal labels (see `provenance/`). Changing the library order changes every
table.

## Identifiers

Public identifiers (folders, keys, table rows) and the internal labels of the development code that appear in the
verbatim provenance records (`provenance/public_ids.json`):

| Public id | Paper name | Internal label |
|---|---|---|
| `crax_womega` | CRAX-WΩ | `mload2b_bin_support` |
| `crax_wu` | CRAX-WU | `v7b_bin_support` |
| `crax_wu_lv` | CRAX-WU-LV | `v6c_bin_support` |
| `crax_womega_certification_steps` | CRAX-WΩ, re-optimized at the certification discretization | `wqc_bin_support` |
| `crax_wu_certification_steps` | CRAX-WU, re-optimized at the certification discretization | `wuc_bin_support` |
| `crax_mwomega` | CRAX-MWΩ (printed resin, 2 % window) | `m3w_bin_support` |
| `crax_mpomega` | CRAX-MPΩ (printed resin, peak load, 2 % window) | `m3p_bin_support` |
| `crax_mwomega_0p6` | CRAX-MWΩ_0.6 (printed resin, work, 0.6 % window) | `m4w_bin_support` |
| `crax_mpomega_0p6` | CRAX-MPΩ_0.6 (printed resin, peak load, 0.6 % window) | `m4p_bin_support` |
| `warm_start_beta16`, `warm_start_beta8`, `warm_start_beta4` | printed-resin work recipe warm-started from CRAX-WΩ, β₀ = 16, 8, 4 | `v3warm16_bin_support`, `v3warm8_bin_support`, `v3warm4_bin_support` |
| `simp_komega` | SIMP-KΩ | `isostiff_binsup` |
| `simp_ku` | SIMP-KU | `slab_nolv_binsup` |
| `crax_womega_threshold05`, `crax_wu_threshold05`, `crax_wu_lv_threshold05` | binarization twins (physical density cut at 0.5) | `mload2b_bin_thr05`, `v7b_bin_thr05`, `v6c_bin_thr05` |
| `running_bond`, `squashed_honeycomb`, `regular_hexagon`, `voronoi_foam` | canonical motifs (cells of the SIMP/canonical baselines) | `rb_binsup`, `hc_binsup`, `hex_binsup`, `voronoi_binsup` |
| `glass_sponge`, `hierarchical`, `triangulated` | canonical motifs | same |
| `lloyd_voronoi_NN` | random Voronoi foams | `voronoi_ladder_NN` |
| `bimodal_foam_NN`, `labyrinth_NN` | random bimodal foams, labyrinths | same |
| `stretched_labyrinth_NN` | random stretched labyrinths | `stretched_lab_NN` |
| `jittered_running_bond_NN` | random jittered running bonds | `brick_jitter_NN` |
| `strut_network_NN` | random strut networks (Mikado) | `mikado_NN` |

## Verification

With the inputs above, steps 1-3, 5, 6 and 7 reproduce the stored outputs of the original study exactly: all 264
cells (the 18 read from `designs/` included), the library metadata and the renders (pixel for pixel), every value of `descriptors.csv`, the class votes and
fingerprints, the motif-distance table and summary (D_ref 0.159 / 0.147, Mantel r 0.54 / 0.55 / 0.74), the rater key
(`prepare`), the unblinded answers and Fleiss kappa (0.696 / 0.611), and the VLM table. `check_paper_numbers.py` passes
for every number the paper quotes from the study, including all cells of the SI descriptor-values, motif-distance and
rater tables. Re-running step 4 on a CPU gives embeddings with cosine similarity >= 0.999996 to the stored ones; with
them, every value quoted in the paper is unchanged (third decimals of some CLIP scores move).

## Caveats

- **Three-way ties in the VLM study** (stated in the SI). For seven images (7 of the 138 forced-choice majorities: 3
  biological, 4 origin), the three option orders gave three different answers. The original script kept an arbitrary member of the tie (Python set order),
  so these choices cannot be re-derived from the answers; `07_vlm_naming.py` takes them from the original table and
  lists them in `vlm_summary.json`. Two of them are CRAX designs (CRAX-WU and CRAX-WΩ re-optimized, origin: chosen
  "biological or natural"; "computer-optimized design" was among the three answers), so the count "9 of 12 CRAX designs
  computer-optimized" would be 9-11 under other tie choices, and "31 of 48 random structures" 31-33.
- **Joint image-text space** (stated in the SI). The renders and vectors of the original computation are lost; a re-run
  (`08_joint_space.py`) reproduces the nearest phrase of 11 of 12 images. In the re-run the regular hexagon lands
  nearest an anchor word instead of its own description, so six images, not the stored seven, lie nearest their own
  description (see `provenance/README.md`). The SI figure and the number seven use the stored result
  (`provenance/single_rater_naming/joint_space_original.json`).
