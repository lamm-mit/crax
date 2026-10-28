# Figures of the paper

One script per figure of the main text (Figs. 1-6) and the Supplementary Information (Figs. S1-S21). The scripts read
only repository data (`data/`, `designs/`, `experiments/printed/results/`, `analysis/morphology/`); nothing is
simulated. Every figure renders on a CPU in seconds.

```bash
pip install -e .[figures]               # numpy, scipy, matplotlib, pypdf, cmcrameri, Pillow
python paper/figures/make_all.py        # every figure -> paper/figures/out/ (PDF + 300-dpi PNG), about 2 min
python paper/figures/fig3_direction.py  # or one figure
```

`out/` is not versioned. Composed main figures also leave their panels in `out/panels/<figure>/`; scripts that
recompute statistics write the numbers they print to `out/<figure>_numbers.json` (Fig. 5: `out/fig5_motifs_claims.csv`).

**Fonts.** The figures use GNU FreeSans (a Helvetica-style font; body text 8 pt, never below 7 pt, panel letters 11 pt
bold, all text black unless it names a design in its color). Install it (`apt install fonts-freefont-ttf`, or unzip
the TTF files of <https://ftp.gnu.org/gnu/freefont/> into `paper/figures/fonts/`, or point `CRAX_FONT_DIR` at them).
Without it the figures are drawn in the default sans-serif font, with a warning.

**Versions.** The published figures were drawn with matplotlib 3.10 (3.10.0 for Figs. 3, 5 and 6, 3.10.8 for the
others). Other patch versions shift multi-line text and the resampling of small cell images by a pixel; numbers and
layout do not change.

## Shared modules

| Module | Content |
|---|---|
| `style.py` | typography, the design palette (one color and one full name per design), neutrals and color maps, inch-based layout helpers, native-grid cell images, saving, composition of panels into a page (`compose`, `stack`), SI scaling (`render`) |
| `datasets.py`, `estimators.py` | certification and rose rows, statistics files; bootstrap intervals, paired / unpaired randomization tests, Holm adjustment, CVaR (the certification estimators, seeded as published) |
| `morphology.py` | readers and checks of the morphology study (Fig. 5, S15, S16) |
| `inverse_identification.py` | readers, pool objective and drawing helpers of the inverse identification (S13, S14) |
| `printed_tests.py` | readers and helpers of the printed-test SI figures (S18-S21) |

## Figure, script, data

| Paper | Script | Data |
|---|---|---|
| Fig. 1 framework | `fig1_framework.py` | `data/optimization/crax_womega_batch_iteration200.npz`, `data/optimization/crax_womega_batch_iteration200_sensitivity.npz`, `data/gradient_checks/exact_adjoint/S1-S5.json`, `data/optimization/continuation_frames.npz` |
| Fig. 2 standard problems, certification | `fig2_certification.py` | `data/standard_problems/{twin_rows.csv, fields/}`, `designs/<key>/`, `data/certification/{certification_rows.csv, statistics_anchor_crax_wu.json, statistics_anchor_crax_wu_lv.json}` |
| Fig. 3 direction dependence | `fig3_direction.py` | `data/directional/{rose_rows.csv, rose_statistics.json, direction_dependence*.json}`, `data/cracked_specimens/{kq_rose_statistics.json, kq_rose_crax_mwomega.json}`, `designs/<key>/design.npy` |
| Fig. 4 printed lattices | `fig4_experiments.py` | `experiments/printed/results/{values.csv, statistics.json, gauge_strain_curves.npz, direction_dependence.json}`, `data/printed/{specimen_masks.npz, video_final_frame_crops*.npz, crack_paths.csv, crack_paths_summary.json}`, simulated D as Fig. 3 |
| Fig. 5 motifs | `fig5_motifs.py` | `analysis/morphology/results/` (library, descriptors, classes, fingerprints, motif distances, rater answers, VLM table), `data/morphology/embeddings.npz` |
| Fig. 6 mechanisms | `fig6_mechanisms.py` | `data/scale_transfer/{supercell_4x4_damage/, single_cell_curves.npz, supercell_rows.csv, scale_ladder.csv}`, `data/cracked_specimens/{sent_crack_geometry.json, sent_rows.csv, compact_tension_crack_paths*.csv, compact_tension_crack_paths_summary.json}`, `data/printed/crack_paths.csv`, `designs/<key>/design.npy` |
| Fig. S1 optimization histories | `si_fig01_continuation.py` | `data/optimization/traces/` |
| Fig. S2 discretization bias | `si_fig02_ladder.py` | `data/protocol/{factorial_rows.csv, paired_advantage.csv}` |
| Fig. S3 Wu-Nguyen reproductions; V-notch twins | `si_fig03_reproductions.py` (two PDFs: `si_fig03_wu_nguyen`, `si_fig03_vnotch_twins`) | `data/verification/wu_nguyen_2018/`; `data/standard_problems/{curves.csv, twin_rows.csv, fields/}` |
| Fig. S4 thin members | `si_fig04_thin_members.py` | `data/verification/thin_wall_sweep.json` |
| Fig. S5 scale transfer | `si_fig05_scale_transfer.py` | `data/scale_transfer/scale_ladder.csv` |
| Fig. S6 CRAX-WΩ against every design | `si_fig06_direction_forest.py` | `data/directional/rose_statistics.json` |
| Fig. S7 roses | `si_fig07_roses.py` | `data/directional/{rose_rows.csv, rose_statistics.json}`, `data/scale_transfer/supercell_rose_summary.csv` |
| Fig. S8 virtual cracked specimens | `si_fig08_cracked_specimens.py` | `data/cracked_specimens/{specimen_figure_cache.npz, specimen_figure_numbers.json}` |
| Fig. S9 compact-tension roses | `si_fig09_compact_tension_roses.py` | `data/cracked_specimens/compact_tension_summary.csv` |
| Fig. S10 knockouts | `si_fig10_knockouts.py` | `data/knockouts/{knockout_sites.csv, knockout_summary.json}`, `designs/<key>/design.npy` |
| Fig. S11 exact-adjoint re-optimization | `si_fig11_exact_adjoint.py` | `designs/{crax_womega, crax_womega_exact_adjoint}/unbinarized_physical_density.npy`, `data/directional/` |
| Fig. S12 inverse identification, level 1 | `si_fig12_inverse_level1.py` | `data/inverse_identification/level1_archived_histories/` |
| Fig. S13 inverse identification, level 2 | `si_fig13_inverse_level2.py` | `data/inverse_identification/level2/` |
| Fig. S14 blind identification | `si_fig14_inverse_blind.py` | `data/inverse_identification/blind/`, `designs/crax_womega/design.npy` |
| Fig. S15 structures of the morphology study | `si_fig15_structure_library.py` | `analysis/morphology/results/{library.csv, library.npz}` |
| Fig. S16 joint image-text space | `si_fig16_joint_space.py` | `analysis/morphology/provenance/single_rater_naming/{joint_space_original.json, descriptions_reconstructed.json}`, `analysis/morphology/results/library.npz` |
| Fig. S17 fabrication photographs | `si_fig17_fabrication_photos.py` | `data/printed/photos/` (1600-px previews; full resolution in the Zenodo record) |
| Fig. S18 every tensile test | `si_fig18_tensile_curves.py` | `experiments/printed/results/{values.csv, gauge_strain_curves.npz}`, `data/printed/tests.csv` |
| Fig. S19 CRAX-WΩ by load direction | `si_fig19_crax_womega_directions.py` | `experiments/printed/results/{statistics.json, values.csv}` |
| Fig. S20 test-day effect | `si_fig20_test_day.py` | `experiments/printed/results/{statistics.json, values.csv}` |
| Fig. S21 measured against predicted | `si_fig21_predictions.py` | `experiments/printed/results/{statistics.json, values.csv, gauge_strain_curves.npz}`, `data/printed/{simulated_dogbones.csv, predictions/simulated_dogbone_curves.npz}` |

## Verification

Every figure was rendered from the repository data and compared with the figure files of the paper (text of each PDF
read back word by word; pages rasterized at 300 dpi and compared pixel by pixel). All 27 figure files have the paper's
size and exactly the paper's text, numbers included. Pixel differences above 0.3 (on a 0-1 scale): none for the SI
figures except Fig. S2 (0.03 %, marker overlap) and Fig. S17 (photographs redrawn from the 1600-px previews); main
figures 0.00-0.10 % with the matplotlib version they were drawn with (composition of the panels; panels themselves
are pixel-identical), up to 0.5 % with the other 3.10 patch version (cell thumbnails).

**Changes after the comparison (2026-10-22, author).** Fig. 3a shows the evaluated CRAX-MWΩ cell (physical density
above 0.5, as in Fig. 2c) instead of the 0.5 cut of its raw design variables, and Fig. 6g carries direct design labels
with leaders (y axis to 1.20). Fig. 4b, c add CRAX-WΩ at φ = 0 beside CRAX-MWΩ (open mean markers in c: optimized over
random directions); row 2 of Fig. 4 is 0.30 in taller, panel d unchanged. All changes are in the development scripts of
the paper's figures as well.

**Changes after the comparison (2026-10-27, author).** Fig. 1a and c plot stress instead of load (a: stress and strain
as axis labels on a framed card). Fig. 1d shows the exact-adjoint gradient of CVaR_0.5 on the batch of Fig. 1a-c
(`reproduce/batch_sensitivity.py`), drawn as an isometric relief over the design plane (height: the gradient; green,
add material; purple, remove), with the gradient check as an inset of computed against finite-difference slopes
(colour: the gradient; open markers: random directions; shapes: the five design states), instead of the discrepancy
dot plot. Text identical to the paper figure; pixel differences 0.5 %.
