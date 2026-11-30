# Data

Processed data behind every figure and table of the paper, small enough for the repository (about 43 MB, no file above
4 MB). Designs are in [`../designs/`](../designs/), run recipes and evaluation protocols in [`../configs/`](../configs/).

Zenodo DOI: 10.5281/zenodo.23674660

The Zenodo record (one record, data CC BY 4.0, code Apache-2.0) holds what is too large for the repository: the
processed videos of the printed tests, their load records, gauge tracks, frame times and calibration images, the
full-resolution fabrication photographs, raw field histories (standard problems, supercells, compact-tension specimens),
the optimization histories and the complete inverse-identification run folders. [`zenodo_manifest.json`](zenodo_manifest.json)
lists every archive, its files, size and which results need it. `python scripts/download_data.py` downloads and extracts
it into `data/zenodo/` (`--list` shows the archives, `--only NAME ...` selects some); it reads the DOI from the line
above and stops with a message while the record is unpublished. No figure or table needs the bundle.

## License

Everything under `data/` and `designs/` is licensed under the Creative Commons Attribution 4.0 International license
(CC BY 4.0, [`LICENSE`](LICENSE)). The code of this repository is licensed under Apache-2.0 ([`../LICENSE`](../LICENSE)).

## Conventions

- **Design names.** Tidy tables carry a `design` column with the folder name in `designs/` (e.g. `crax_womega`) and,
  where the evaluation recorded a run label, a `source_label` column with that label. Every other identifier inside the
  tables and JSON files (keys, reference names, specimen designs) uses the public name: the design key,
  `<key>_unbinarized` for an unbinarized evaluation of a design whose folder holds the binarized design (e.g.
  `crax_wu_lv_unbinarized`), or a descriptive name for development designs without a folder (ablation tables). JSON
  files keep the recorded labels in a top-level `source_labels` map ({public name: [recorded labels]}) and in a
  `source_label` field of rows. [`design_labels.json`](design_labels.json) maps every recorded label to its public name,
  design folder, state and paper name (`../docs/provenance.md` explains the labels). Printed tests: the `design` column
  holds the public name (`solid_vertical`, `solid_flat` for the solid dogbones); specimen IDs (e.g. `wq150d1`) and test
  names keep the design code engraved on the specimen (`printed_specimen_codes` in `design_labels.json`). The
  observation files `inverse_identification/**/curves/obs.npz` keep the recorded `design_label` (their checksums are
  recorded by the identification runs).
- **Specific values** divide work or peak stress by `specific_value_divisor` in `designs/<key>/metadata.json` (the binary
  solid fraction of SI Table S3; SIMP-KU-LV uses its evaluated 0.3504). The rectangular regular-hexagon cell
  (100 x 173 elements) reports work per unit cell area: divide by `ny / nx` (columns `nx`, `ny`).
- **Units.** Code units (E0 = 210, cell width L = 1, plane strain, per unit thickness) unless a column name says
  otherwise (`_mm`, `_N`, `_MPa`, `_mJ`, `_kJ_m3`).
- **Directions.** Periodic campaigns (`angle_deg`) rotate the applied strain: `angle_deg` = phi, the load direction from the
  cell x axis (0 = the optimization direction of the uniaxial designs). Finite specimens (SENT, compact tension, dogbones,
  printed specimens) rotate the lattice inside the specimen by the label L (`angle_label_deg`); the load then lies at
  `phi_deg` = (L + 90) mod 180 from the cell x axis (label 090 = phi 0).
- **Brittleness regimes.** Compact-tension and crack-path files label the regime `production` (l_ch/L = 1.64,
  the material of the optimizations) or `printed` (l_ch/L = 0.103, the printed-resin estimate); the recorded runs
  called them micro / macro.
- **Realizations.** Certification: seeds 424242-424244 x samples 0-15 (48); roses: seeds 424242-424245 x samples 0-3
  (16, the same at every angle). Protocols: [`../configs/evaluation/`](../configs/evaluation/).
- **Phase-field length.** Every simulated row uses l = 0.025 L ([`../configs/evaluation/`](../configs/evaluation/) states it
  explicitly). Rows labelled `*_l025` are the reference designs re-evaluated at resolution 200 with l = 0.025 L; plain
  reference labels (e.g. `hc_binsup`) are evaluations on the native grid (h = 0.01 L, where 2.5 h = 0.025 L).
- **Integrity.** [`MANIFEST.tsv`](MANIFEST.tsv) lists path, size and SHA-256 of every file in `data/` and `designs/`;
  `python scripts/download_data.py --verify` checks them.

## Figures and tables

Main text (figure numbers of the paper).

| Result | Files (under `data/` unless stated) |
|---|---|
| Fig. 1a-c, one optimization batch | `optimization/crax_womega_batch_iteration200.npz` (recomputable from `optimization/crax_womega_design_variables_iteration200.npy`) |
| Fig. 1d, CVaR gradient | `optimization/crax_womega_batch_iteration200_sensitivity.npz` (exact-adjoint gradients of the batch of Fig. 1a-c; `../reproduce/batch_sensitivity.py`) |
| Fig. 1e, continuation | `optimization/continuation_frames.npz` (density frames and beta / grey traces of CRAX-WΩ, CRAX-WU, CRAX-WU-LV, CRAX-MWΩ) |
| Fig. 2a,b, standard problems | `standard_problems/twin_rows.csv`, `standard_problems/fields/` (design, final damage and boundary nodes of the deterministic field), `standard_problems/curves.csv`, `standard_problems/evaluation_runs.json`; designs in `../designs/standard_problems/` |
| Fig. 2c, design gallery | `../designs/<key>/design.npy` (CRAX-MWΩ: `unbinarized_physical_density.npy` > 0.5), `reference_numbers/fig2_twin_ratios.csv` |
| Fig. 2d,e, uniaxial certification | `certification/certification_rows.csv`, `certification/statistics_anchor_crax_wu.json`, `certification/statistics_anchor_crax_wu_lv.json` |
| Fig. 3, direction dependence | `directional/rose_rows.csv`, `directional/rose_statistics.json`, `directional/direction_dependence.json` (D and intervals), `directional/direction_dependence_with_stiffness.json` (Young's modulus rose), `directional/direction_dependence_crax_mwomega.json`, `directional/direction_dependence_crax_wu_lv.json`, `cracked_specimens/kq_rose_statistics.json`, `cracked_specimens/kq_rose_crax_mwomega.json`, `cracked_specimens/sent_rows.csv`, `../experiments/printed/results/direction_dependence.json` |
| Fig. 4, printed lattices | a: `printed/specimen_masks.npz`, `printed/video_final_frame_crops.npz`, `printed/video_final_frame_crops_extra.npz`, `printed/crack_paths.csv`; b: [`../experiments/printed/results/gauge_strain_curves.npz`](../experiments/printed/results/), `../experiments/printed/results/values.csv`, `../experiments/printed/results/gauge_solid_fraction.csv`; c-f: `../experiments/printed/results/statistics.json`, `../experiments/printed/results/direction_ratios.json`, `../experiments/printed/results/direction_dependence.json`; g: as Fig. 3 plus `../experiments/printed/results/direction_dependence.json`. The printed-test numbers are regenerated by `../experiments/printed/` (see its README) from the inputs in `printed/` (`tests.csv`, `load_records/`, `gauge_tracks/`, `build_plates/`, `simulated_dogbones.csv`, `periodic_cell_predictions.csv`) |
| Fig. 5, motif classes and how the designs fail | a-c: `../analysis/morphology/results/` (library, descriptors, descriptor classes, fingerprints, motif distances), `morphology/embeddings.npz`, `morphology/additional_cells.npz`, `../designs/<key>/`; d: `scale_transfer/supercell_4x4_damage/`; e: `cracked_specimens/sent_crack_geometry.json`, `cracked_specimens/sent_rows.csv`; f: `cracked_specimens/sent_rows.csv`, `../designs/<key>/design.npy`; g: `cracked_specimens/compact_tension_crack_paths.csv`, `..._by_design.csv`, `printed/crack_paths.csv` |

Supplementary figures.

| SI figure | Files |
|---|---|
| Optimization histories (continuation) | `optimization/traces/crax_womega.csv`, `crax_wu.csv`, `crax_wu_lv.csv` |
| Discretization bias (ladder) | `protocol/factorial_rows.csv` (a, b), `protocol/paired_advantage.csv` (c) |
| Wu-Nguyen reproductions | `verification/wu_nguyen_2018/` (curves, summaries, final damage, protocol convergence, digitized references) |
| V-notch twins | `standard_problems/curves.csv`, `standard_problems/fields/vnotch_bending__*.npz`, `standard_problems/twin_rows.csv` |
| Gradient check at five design states | `gradient_checks/exact_adjoint/S1.json` ... `S5.json` |
| Thin members | `verification/thin_wall_sweep.json` |
| Scale transfer | `scale_transfer/scale_ladder.csv` (per-realization rows in `scale_transfer/supercell_rows.csv`) |
| Omnidirectional forest plot | `directional/rose_statistics.json` |
| Directional response (roses) | `directional/rose_rows.csv`, `directional/rose_statistics.json`, `scale_transfer/supercell_rose_summary.csv`, `scale_transfer/supercell_rose_per_angle.csv` |
| Virtual cracked specimens | `cracked_specimens/specimen_figure_cache.npz`, `cracked_specimens/specimen_figure_numbers.json` (raw fields: Zenodo `compact_tension_fields`) |
| Compact-tension roses | `cracked_specimens/compact_tension_summary.csv`, `cracked_specimens/compact_tension_rows.csv` |
| Failure mechanisms (panels not in Fig. 5) | a: `scale_transfer/supercell_4x4_damage/`; b: `scale_transfer/single_cell_curves.npz`, `scale_transfer/supercell_rows.csv`; c: `cracked_specimens/compact_tension_crack_paths_by_design.csv`, `cracked_specimens/compact_tension_crack_paths_summary.json` |
| Single-member knockouts | `knockouts/knockout_sites.csv`, `knockouts/knockout_summary.json`, `knockouts/knockout_rows.csv`, `../designs/<key>/design.npy` |
| Exact-adjoint re-optimization | `../designs/crax_womega/unbinarized_physical_density.npy`, `../designs/crax_womega_exact_adjoint/unbinarized_physical_density.npy`, `directional/rose_rows.csv`, `directional/rose_statistics.json` |
| Inverse identification, level 1 | `inverse_identification/level1_archived_histories/` (Adam run and L-BFGS polish: config, history, result, curves); synthetic histories: `inverse_identification/level1_synthetic/` |
| Inverse identification, level 2 | `inverse_identification/level2/` (observations, identifications, solid-cell scan) |
| Blind identification | `inverse_identification/blind/` |
| Motif study: instruments and controls | `../analysis/morphology/results/` (motif distances, fingerprints, rater answers, VLM table), `morphology/embeddings.npz`, `morphology/vlm_answers.json`, `morphology/vlm_table.csv` |
| Structure library, joint space | `../analysis/morphology/`, `morphology/` |
| Fabrication photographs | `printed/photos/` (1600 px previews; TIFFs in Zenodo `fabrication_photos`) |
| Printed curves, CRAX-WΩ rose, test day, predictions | `../experiments/printed/results/gauge_strain_curves.npz`, `../experiments/printed/results/statistics.json`, `../experiments/printed/results/values.csv`, `../experiments/printed/results/direction_ratios.json`, `../experiments/printed/results/model_predictions.json`; simulations: `printed/simulated_dogbones.csv`, `printed/periodic_cell_predictions.csv`, `printed/predictions/` |

Supplementary tables (SI labels).

| SI table | Files |
|---|---|
| settings, runs | `../configs/optimization/*.json` (the `outcome` block gives final beta and grey fraction), `optimization/traces/` |
| volumes | `../designs/<key>/metadata.json` |
| cert_wulv, cert_wu | `certification/statistics_anchor_crax_wu_lv.json`, `certification/statistics_anchor_crax_wu.json`, `certification/certification_rows.csv` |
| cert_grey (unbinarized designs) | `certification/unbinarized_certification_rows.csv` |
| wu | `verification/wu_nguyen_2018/*/summary.json` |
| twins | `standard_problems/twin_rows.csv` |
| gradcheck, straight-through fidelity | `gradient_checks/exact_adjoint/`, `gradient_checks/exact_adjoint_without_polish/` |
| thinwall | `verification/thin_wall_sweep.json` |
| voigt | `../configs/evaluation/rose.json` (`voigt_unit_trace`) |
| dirprofile, rosecert, roses | `directional/rose_statistics.json`, `directional/rose_rows.csv`; seed and uniform-start rows: `reproducibility/crax_womega_seed_*` |
| direction_D | `directional/direction_dependence.json`, `directional/direction_dependence_printed_regime.json` (l_ch/L = 0.103 block; rows `directional/rose_rows_printed_regime.csv`, every design at l = 0.025 L), `directional/direction_dependence_with_stiffness.json`, `../experiments/printed/results/direction_dependence.json` |
| si_kq | `cracked_specimens/kq_rose_statistics.json` (`sent` block), `cracked_specimens/sent_rows.csv` |
| si_ct | `cracked_specimens/kq_rose_statistics.json` (`ct` block), `cracked_specimens/compact_tension_rows.csv`, `cracked_specimens/compact_tension_designs.csv`, `cracked_specimens/pore_sizes.csv`, `cracked_specimens/compact_tension_calibration.json` |
| si_mech | `reference_numbers/si_mechanisms_table.json` (from `cracked_specimens/sent_crack_geometry.json` and `cracked_specimens/sent_rows.csv`) |
| defects | `knockouts/knockout_summary.json` |
| seeds (CRAX-WU-LV) | `reproducibility/crax_wu_lv_seed_rows.csv`, `reproducibility/crax_wu_lv_seed_statistics.csv` |
| ablations | `reproducibility/ablation_*.csv` (development designs explained in `design_labels.json`), `certification/` (local-volume row) |
| inverse | `inverse_identification/level1_archived_histories/*/result.json` |
| inverse_syn | `inverse_identification/level1_synthetic/summary.csv` (the table) and the five run records `level1_synthetic/<case>/` (config, protocol, result, history) |
| S17 (descriptors, embeddings, raters, naming) | `../analysis/morphology/results/`, `morphology/` |
| printed tests (specimens, video, designs, ratios, direction means, anisotropy, solids, predictions) | inputs in `printed/` (registry `tests.csv`, `load_records/`, `gauge_tracks/`, `gauge_tracker_settings.csv`, `build_plates/`); outputs in `../experiments/printed/results/` (`tests_corrected.csv`, `video_correction_summary.json`, `values.csv`, `statistics.json`, `direction_means.csv`, `direction_ratios.json`, `direction_dependence.json`, `sensitivity_tracked_only.json`, `model_predictions.json`, `gauge_solid_fraction.csv`); mapping table in `../experiments/printed/README.md` |

`reference_numbers/` holds the numbers the paper's figure scripts wrote next to each figure (`fig*_*.json`, `si_*.json`)
and the earlier cross-check files (`crosscheck_*.json`); regenerated figures should reproduce them.

## Folder contents

| Folder | Contents |
|---|---|
| `optimization/` | one optimization batch of CRAX-WΩ and its exact-adjoint gradients, continuation frames, MMA traces |
| `gradient_checks/` | exact adjoint vs straight-through gradient and finite differences, states S1-S5, with and without the complementarity polish |
| `standard_problems/` | twin evaluations of the eight standard problems (canonical boundary conditions only) |
| `certification/` | uniaxial certification rows (48 realizations, resolution 200, 136 x 6) and statistics; unbinarized-design rows |
| `directional/` | 12-direction rose rows (16 realizations per angle) and statistics, direction dependence D, Young's-modulus roses; the l_ch/L = 0.103 roses of CRAX-WΩ, CRAX-WU, the squashed honeycomb and running bond (`rose_rows_printed_regime.csv`; the two reference cells from their matched-length re-run at l = 0.025 L) |
| `cracked_specimens/` | virtual SENT and compact-tension specimens: rows, K_Q statistics, crack paths, figure cache |
| `scale_transfer/` | supercell ladder, supercell roses, 4 x 4 damage frames, single-cell curves |
| `knockouts/` | single-member knockout sites, rows and summaries |
| `reproducibility/` | CRAX-WΩ seeds 2001-2003 and uniform start (rows, statistics), CRAX-WU-LV seed runs, ablation evaluations |
| `verification/` | Wu and Nguyen (2018) reproductions, thin-wall resolution sweep |
| `protocol/` | discretization-bias factorial and paired-advantage ladder |
| `inverse_identification/` | levels 1 (archived and synthetic histories) and 2 and blind identification (configs, histories, results, curves) |
| `morphology/` | embeddings, answers of the vision-language naming study, the six motif cells that are not in `designs/` |
| `printed/` | printed tensile tests, inputs of `../experiments/printed/`: registry of the 77 tests of record, load records, full-precision video gauge tracks and tracker settings, build-plate manifests, simulated dogbones and periodic-cell predictions; crack paths, specimen masks, video frame crops, solid moduli, photographs |
| `reference_numbers/` | numbers written by the paper figure scripts |
