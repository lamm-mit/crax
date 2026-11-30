# Provenance: internal labels and paper names

The development code recorded runs and evaluations under internal labels. The public repository uses the paper's names
(design keys = folder names in `designs/`). This page maps every internal label to its public name and to the paper
figures and tables it feeds. `data/design_labels.json` is the machine-readable label map used by the figure scripts;
`runs/` below denotes the archive of the original run folders.

## Designs

| Design key | Paper name | Recorded label (binarized) | Unbinarized label | Run folder | Feeds |
|---|---|---|---|---|---|
| `crax_womega` | CRAX-WΩ | `mload2b_bin_support` | `mload2b_randangle_nolv` | runs/mload2b_randangle_nolv_20260803/work | Figs. 1-5; SI Tables S2, S3, dirprofile, rosecert, roses, si_kq, si_ct, si_mech; SI roses, specimens, exact-adjoint re-optimization, inverse |
| `crax_wu` | CRAX-WU | `v7b_bin_support` | `v7b_nolv2pct` | runs/cell_v7b_nolv_2pct_20260711_132459/work | Figs. 2-5; SI Tables S2, S3, cert_wu, cert_wulv, dirprofile, roses, si_kq, si_ct, defects |
| `crax_wu_lv` | CRAX-WU-LV | `v6c_bin_support` | `v6c_2pct` | runs/cell_v6c_cvar4_2pct_20260709_155103/work (copy: runs/canonical_vs_optimized/v6c_2pct) | Figs. 2, 3, 5; SI Tables S2, S3, cert_wulv, cert_wu, cert_grey, dirprofile, roses, si_kq, si_ct, defects, seeds; SI ladder |
| `crax_mwomega` | CRAX-MWΩ | `m3w_bin_support` | - | runs/CRAX_WQ_Macro_v3_20260911_053023/work | Figs. 2c, 3, 4, 5; SI Tables S2, si_kq, si_ct; SI CT roses, S17 |
| `simp_ku` | SIMP-KU | `slab_nolv_binsup` | `naive_slab_nolv` | runs/uploads/naive_slab_nolv | Figs. 2, 3, 5; SI Tables S2, S3, cert_*, cert_grey, dirprofile, rosecert, si_kq, defects |
| `simp_ku_lv` | SIMP-KU-LV | `slab_lv_binsup` | `naive_slab` | runs/canonical_vs_optimized/naive_slab | Figs. 2, 3; SI Tables S2, S3, cert_*, dirprofile, rosecert, seeds (LV slab, unbinarized); SI ladder |
| `simp_komega` | SIMP-KΩ | `isostiff_binsup` | `isostiff_pw` | runs/isostiff_presetworst_v4_20260821_150025/stiffness | Figs. 2, 3, 5; SI Tables S2, S3, cert_*, cert_grey, dirprofile, rosecert, si_kq, defects; SI scale |
| `running_bond` | running bond | `rb_binsup` | `running_bond_rot90` | runs/canonical_vs_optimized/running_bond_rot90 | Figs. 2-5; SI Tables S3, cert_*, cert_grey, dirprofile, rosecert, roses, si_kq, si_ct, defects |
| `squashed_honeycomb` | squashed honeycomb | `hc_binsup` | `honeycomb_rot90` | runs/canonical_vs_optimized/honeycomb_rot90 | Figs. 2-5; SI Tables S3, cert_*, cert_grey, dirprofile, rosecert, roses, si_kq, si_ct, defects |
| `regular_hexagon` | regular hexagon | `hex_binsup` | `hex_regular_rect` | runs/canonical_vs_optimized/honeycomb_regular_rect (100 x 173) | Figs. 2-5; SI Tables S3, cert_*, dirprofile, rosecert, roses, si_kq, si_ct |
| `voronoi_foam` | Voronoi foam | `voronoi_binsup` | `voronoi` | runs/canonical_vs_optimized/voronoi | Figs. 2, 3, 5; SI Tables S3, cert_*, dirprofile, rosecert, roses, si_kq, defects |
| `crax_womega_exact_adjoint` | CRAX-WΩ, re-optimized with the exact adjoint | `padj_bin_support` | - | runs/mload2b_randangle_nolv_padj_20261007 | SI exact-adjoint section and figure; Tables dirprofile, rosecert ("CRAX-WΩ, re-optimized") |
| `crax_womega_seed2001` | CRAX-WΩ, seed 2001 | `wq_seed2001_bin_support` | `wq_seed2001` | runs/wq_seed2001_20261008 | SI repeated runs; Tables dirprofile, rosecert |
| `crax_womega_seed2002` | CRAX-WΩ, seed 2002 | `wq_seed2002_bin_support` | `wq_seed2002` | runs/wq_seed2002_20261008 | SI repeated runs; Tables dirprofile, rosecert |
| `crax_womega_seed2003` | CRAX-WΩ, seed 2003 | `wq_seed2003_bin_support` | `wq_seed2003` | runs/wq_seed2003_20261008 | SI repeated runs; Tables dirprofile, rosecert |
| `crax_womega_uniform_start` | CRAX-WΩ, uniform start | `wq_uniform_bin_support` | `wq_uniform` | runs/wq_uniform_20261008 | SI ablations (initial design); Tables dirprofile, rosecert |
| `crax_womega_certification_steps` | CRAX-WΩ, re-optimized at the certification discretization | `wqc_bin_support` | `CRAX_WQ_Conv` | runs/CRAX_WQ_Conv_20260912_001747/work | SI optimization fidelity; S17 morphology; SI scale ladder |
| `crax_wu_certification_steps` | CRAX-WU, re-optimized at the certification discretization | `wuc_bin_support` | `CRAX_WU_Conv` | runs/CRAX_WU_Conv_20260912_001748/work | SI optimization fidelity; S17 morphology; SI scale ladder |
| `crax_mpomega` | CRAX-MPΩ (peak-load objective, random directions, l_ch/L = 0.10, 2 % window) | `m3p_bin_support` (short: `M3P`, `m3p`) | - | runs/CRAX_WQ_Macro_v3_20260911_053023/peak_load | SI S17 morphology; SI printed-test predictions |
| `crax_mwomega_0p6` | CRAX-MWΩ_0.6 (work objective, random directions, l_ch/L = 0.10, 0.6 % window) | `m4w_bin_support` (short: `M4W`, `m4w`) | - | runs/CRAX_WQ_Macro_v4_20260911_182617/work | SI S17 morphology; SI printed-test predictions |
| `crax_mpomega_0p6` | CRAX-MPΩ_0.6 (peak-load objective, random directions, l_ch/L = 0.10, 0.6 % window) | `m4p_bin_support` (short: `M4P`, `m4p`) | - | runs/CRAX_WQ_Macro_v4_20260911_182617/peak_load | SI S17 morphology; SI printed-test predictions |
| `warm_start_beta16` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 16 | `v3warm16_bin_support` | - | runs/CRAX_WQ_Macro_v3warm_20260925_035053 | S17 morphology |
| `warm_start_beta8` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 8 | `v3warm8_bin_support` | - | runs/CRAX_WQ_Macro_v3warm8_20260925_140838 | S17 morphology |
| `warm_start_beta4` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 4 | `v3warm4_bin_support` | - | runs/CRAX_WQ_Macro_v3warm4_20260925_140839 | S17 morphology |
| `crax_wu_lv_replicate` | CRAX-WU-LV recipe, replicate (same seed and configuration) | `v6f_seedless` | - | runs/cell_v6f_seedless2pct_20260711_115942/work | SI Table seeds (CRAX-WU-LV recipe) |
| `crax_wu_lv_seed888` | CRAX-WU-LV recipe, seed 888 | `v6c_rep888` | - | runs/cell_v6c_rep888_20260717_161705/work | SI Table seeds (CRAX-WU-LV recipe) |
| `crax_wu_lv_seed999` | CRAX-WU-LV recipe, seed 999 | `v6c_rep999` | - | runs/cell_v6c_rep999_20260717_161705/work | SI Table seeds (CRAX-WU-LV recipe) |
| `crax_wu_lv_seed777` | CRAX-WU-LV recipe, seed 777 (continuation stalled) | `v6c_rep777` | - | runs/cell_v6c_rep777_20260711_112718/work | SI Table seeds (CRAX-WU-LV recipe) |
| `crax_wu_lv_seed888_rerun` | CRAX-WU-LV recipe, seed 888, re-run | `v6c_rep888_sharpclock` | - | runs/v6c_rep888_sharpclock_20260723_233029/work | SI Table seeds (CRAX-WU-LV recipe) |
| `crax_wu_lv_seed777_rerun` | CRAX-WU-LV recipe, seed 777, re-run | `v6c_rep777_sharpclock` | - | runs/v6c_rep777_sharpclock_20260726_230000/work | SI Table seeds (CRAX-WU-LV recipe) |

Label families: `*_bin_support` / `*_binsup` = binarized by the support rule (or, for the printed-regime
labels `m3w`, `m3p`, `m4w`, `m4p`, `v3warm*`, at physical density 0.5; see each `metadata.json`); `*_l025` = the
reference designs re-evaluated at resolution 200 with the phase-field length 0.025 L stated explicitly (the earlier
rows of these designs had read the length from the mesh, l = 2.5 h = 0.0125 L, and are not used); `*_ctl` = CRAX-WΩ
re-run as a same-GPU control in the seed study. Short labels of the finite-specimen and printed campaigns: `WQ`/`wq` =
CRAX-WΩ, `WU`/`wu` = CRAX-WU, `WULV` = CRAX-WU-LV, `M3W`/`m3w` = CRAX-MWΩ, `WQc`/`WUc` = the certification-
discretization re-optimizations, `hc` = squashed honeycomb, `hex` = regular hexagon, `rb` = running bond, `solid`,
`solidflat` = solid references. Internal run families: `mload2b` = random-direction work recipe (CRAX-WΩ),
`v7b` = uniaxial work recipe without local volume (CRAX-WU), `v6c` = uniaxial work recipe with local volume
(CRAX-WU-LV), `slab` / `naive_slab` = stiffness-optimal SIMP slabs, `isostiff` = worst-case stiffness (SIMP-KΩ),
`m3`/`m4` = printed-regime (l_ch/L = 0.10) recipes with a 2 % / 0.6 % window, `w`/`p` = work / peak load (so `m3w` = CRAX-MWΩ, `m3p` = CRAX-MPΩ, `m4w` = CRAX-MWΩ_0.6, `m4p` = CRAX-MPΩ_0.6), `padj` =
exact adjoint, `Conv` / `wqc` / `wuc` = re-optimized at the certification discretization, `v3warm` = warm starts.
`v6f_seedless` is the same-seed replicate of the CRAX-WU-LV run (its first iteration matches the original to 1e-13;
the name refers to an initialization option that did not take effect).

Development designs that appear only in the ablation evaluation files (`data/reproducibility/ablation_*.csv`):

| Label | Public name in the data | Meaning |
|---|---|---|
| `web_v6b` | `crax_wu_lv_recipe_window_1p2_percent` | CRAX-WU-LV recipe optimized at a 1.2 % strain window (the 1.2 % twin of the SI ablation table) |
| `v7a_nolv3pct` | `crax_wu_recipe_window_3_percent` | CRAX-WU recipe (no local-volume constraint) at a 3 % window, batch 3 (the 3 % twin) |
| `v5_warmslab` | `warm_start_from_simp_ku_lv_window_1p2_percent` | work objective warm-started from the LV slab at a 1.2 % window (SI ablations, warm starts) |
| `v6cb1_batch1` | `crax_wu_lv_recipe_batch_1` | CRAX-WU-LV recipe with one realization per iteration (batch size 1) |
| `v9_finetrain` | `crax_wu_lv_recipe_batch_1_steps_68` | batch-of-one CRAX-WU-LV recipe with 68 load steps |

The rows of one further development design (`foam_v4`, not discussed in the paper) were removed from the ablation
tables.

## Public names inside the data files

Every recorded label inside the shipped tables and JSON files was replaced by its public name; the recorded label is
kept next to it (`source_label` column of tidy tables; `source_label` field of JSON rows; top-level `source_labels`
map {public name: [recorded labels]} of JSON files). Public names are the design key (binarized design as in
`designs/<key>/design.npy`), `<key>_unbinarized` for an unbinarized evaluation of a design whose folder holds the
binarized design (e.g. `v6c_2pct` -> `crax_wu_lv_unbinarized`, `naive_slab` -> `simp_ku_lv_unbinarized`,
`honeycomb_rot90` -> `squashed_honeycomb_unbinarized`), `crax_womega_control` for the same-GPU control
(`mload2b_bin_support_ctl`), the names of the table above for development designs, and `solid` for the simulated
solid cell. Printed specimens: the design code engraved in the specimen IDs maps `wq` -> `crax_womega`, `wu` ->
`crax_wu`, `m3w` -> `crax_mwomega`, `hc` -> `squashed_honeycomb`, `hex` -> `regular_hexagon`, `rb` -> `running_bond`,
`solid` -> `solid_vertical`, `solidflat` -> `solid_flat`; specimen IDs and test names keep the engraved codes. The
flat solid of test 12 of session 20261009_191117 was typed `solidflatd1` at test and is named `solidflat F1` (test
`20261009_191117_12_solidflat-F1`), like the other flat solids. `data/design_labels.json` is the complete map. Not
relabelled: the observation files `data/inverse_identification/**/curves/obs.npz` (their `design_label` array keeps the
recorded label because the identification runs record the files' checksums) and the run records inside the Zenodo
archives (file and folder names are public; contents keep the recorded labels). Development paths inside the data
were replaced by their public counterparts where one exists (e.g. the design files of the inverse identification ->
`designs/<key>/design.npy`, their physics source -> `configs/optimization/crax_wu_lv.json`); development scripts are
cited as "development analysis script (not public)".

## Standard problems (twins)

| Problem key | Paper name | Internal benchmark | Optimization runs |
|---|---|---|---|
| `vnotch_bending` | V-notch bending | `notched_tpb_canon_v` | `suite_tpb_vnotch_twins_v035_64x32_20260915`, `suite_tpb_vnotch_unbiased_v035_64x32_20260915` |
| `slot_notch_bending` | Slot-notch bending | `notched_tpb_canon` | `suite_tpb_canon_twins_v035_64x32_20260912`, `suite_tpb_canon_unbiased_v035_64x32_20260913` |
| `unnotched_bending` | Unnotched bending | `unnotched_tpb_canon` | `suite_tpb_canon_twins_v035_64x32_20260912`, `suite_tpb_canon_unbiased_v035_64x32_20260913` |
| `sent_shear` | SENT shear | `precracked_shear_canon` | `suite_shear_mixed_canon_unbiased_v035_48x48_20260913`, `suite_shear_mixed_canon_v035_48x48_20260913` |
| `sent_mixed_mode` | Mixed-mode SENT | `precracked_mixed_canon` | `suite_shear_mixed_canon_unbiased_v035_48x48_20260913`, `suite_shear_mixed_canon_v035_48x48_20260913` |
| `cantilever_bottom_corner` | Cantilever (bottom corner) | `cantilever_bot` | `suite_cantilever_bot_peak_unbiased_v035_64x32_20261009`, `suite_cantilever_bot_peak_v035_64x32_20261009`, `suite_cantilever_unbiased_v035_64x32_20260913`, `suite_cantilever_variants_v035_64x32_20260913` |
| `precracked_cantilever` | Pre-cracked cantilever | `cantilever_precracked` | `suite_cantilever_precracked_peak_unbiased_v035_64x32_20261009`, `suite_cantilever_precracked_peak_v035_64x32_20261009`, `suite_cantilever_precracked_unbiased_v035_64x32_20260915`, `suite_cantilever_precracked_v035_64x32_20260915` |
| `l_bracket` | L-bracket (Winkler) | `l_shaped_winkler` | `suite_lbracket_winkler_peak_unbiased_v035_48x48_20261009`, `suite_lbracket_winkler_peak_v035_48x48_20261009`, `suite_lbracket_winkler_unbiased_v035_48x48_20260913`, `suite_lbracket_winkler_v035_48x48_20260913` |
| `cantilever_top_corner` | Cantilever, top-corner load (text only) | `cantilever` | `suite_cantilever_unbiased_v035_64x32_20260913` |
| `cantilever_mid_height` | Cantilever, mid-height load (text only) | `cantilever_mid` | `suite_cantilever_unbiased_v035_64x32_20260913`, `suite_cantilever_variants_v035_64x32_20260913` |

Suites named `*_unbiased_*` are the uniform starts, the others the warm starts (from the stiffness twin of the
same suite); objective folders `work`, `peak_load`, `stiffness`. Evaluation runs (`data/standard_problems/`, column
`evaluation_run`): `vnotch_bending` = bc_controls_tpb_vnotch, `bending_warm` = bc_controls_tpb_canon_twins,
`bending_uniform` = bc_controls_tpb_canon_unbiased, `sent_shear` = bc_controls_shear_canon_uy020,
`cantilever_work_warm` = bc_controls_cantilever_variants, `cantilever_work_uniform` = bc_controls_cantilever_unbiased,
`cantilever_peak` = bc_controls_cantilever_bot_peak, `precracked_cantilever_work` = bc_controls_cantilever_precracked,
`precracked_cantilever_peak` = bc_controls_cantilever_precracked_peak, `l_bracket_work` =
bc_controls_lbracket_winkler_uy030, `l_bracket_peak` = bc_controls_lbracket_winkler_peak_uy030,
`sent_mixed_mode_warm` = bc_controls_shear_mixed_canon, `sent_mixed_mode_uniform` = bc_controls_shear_mixed_canon_unbiased.

## Datasets

Source paths are relative to the development tree (`runs/` = run archive).

| Public path (under `data/`) | Source | Feeds |
|---|---|---|
| `optimization/crax_womega_batch_iteration200.npz` | paper_figs/data/wq_batch_it200.npz | Fig. 1a-c |
| `optimization/crax_womega_batch_iteration200_sensitivity.npz` | computed in this repository by reproduce/batch_sensitivity.py (2026-10-27; development copy paper_figs/data/wq_batch_it200_sensitivity.npz) | Fig. 1d |
| `optimization/continuation_frames.npz` | paper_figs/pnas/data/fig1e_frames.npz (keys relabelled) | Fig. 1e |
| `optimization/traces/` | paper_figs/data/si/traces/ | SI continuation figure; Table S2 |
| `gradient_checks/` | grad_fidelity/S1-S5.json, grad_fidelity_nopolish/S1-S5.json | SI Fig. S4; SI gradient-check and straight-through-fidelity tables |
| `standard_problems/` | benchmark_canon_20260912/bc_controls_*/{rows.csv, summary.json, histories/} (canonical boundary conditions; histories slimmed to curves + final damage) | Fig. 2a,b; SI V-notch figure; Table twins |
| `certification/certification_rows.csv` | eval_l025/cert_s42424{2,3,4}/, cert_rect_s*/ (references, l = 0.025 L); runs/eval_fixed/partial_res200_{v6c,v7b}_bin_support.csv (CRAX) | Fig. 2d,e; Tables cert_wu, cert_wulv |
| `certification/certification_rows.csv`, design `running_bond_phi90` | eval_l025/cert_s42424{2,3,4}/partial_res200_rb90_binsup_l025.csv: running bond loaded along its bricks (phi = 90 deg), certification protocol, 2026-11-09 (benchmark_fixed_fields.py + --sample-range; seed 424242 samples 0-1 on an RTX 4000 Ada, the rest on V100S node1228/1229; 12 rows reproduce the 90-deg rose rows to 1.6e-9) | Fig. 2d,e; Tables cert_wu, cert_wulv |
| `certification/statistics_anchor_*.json` | eval_l025/cert_l025_stats_{v7b,v6c}_bin_support.json (since 2026-11-09 with `running_bond_phi90`, computed after both anchors; Holm over eight references) | Fig. 2d,e; Tables cert_wu, cert_wulv |
| `certification/unbinarized_certification_rows.csv` | runs/eval_fixed/partial_res200_{v6c_2pct, naive_slab_nolv, isostiff_pw, running_bond_rot90, honeycomb_rot90}.csv | Table cert_grey |
| `directional/rose_rows.csv` | runs/eval_fixed/joint_angle_deg*/ (CRAX-WΩ, -WU, -WU-LV, -MWΩ); eval_l025/rose_deg*/, rose_rect_deg*/ (references, exact adjoint) | Fig. 3; Tables dirprofile, rosecert, roses |
| `directional/rose_rows_printed_regime.csv` | conv_study/tier1/macro_cert/joint_angle_deg*/ (CRAX-WΩ `mload2b_bin_support`, CRAX-WU `v7b_bin_support`); macro_l025_20261022/ (squashed honeycomb `hc_binsup_l025`, running bond `rb_binsup_l025`: the matched-length re-run at l = 0.025 L of 2026-10-22, same designs; the earlier rows at the fallback l = 0.0125 L are not shipped) | Table direction_D (l_ch/L = 0.103 block); SI S18.5 periodic-cell predictions |
| `printed/periodic_cell_predictions.csv` | the rows of `directional/rose_rows_printed_regime.csv` at 0 and 90 deg (CRAX-WU at 0 deg), every cell at l = 0.025 L | SI S18.5 periodic-cell predictions (step 11 of `experiments/printed/`) |
| `directional/rose_statistics.json` | eval_l025/rose_l025_stats.json | Fig. 3; SI forest, roses, exact-adjoint re-optimization |
| `directional/direction_dependence*.json` | eval_l025/direction_dependence{,_v2}.json, conv_study/tier1/direction_dependence_macro_v2.json superseded by macro_l025_20261022/direction_dependence_macro_v2_l025.json (printed regime: the same analysis after the matched-length re-run of the squashed honeycomb and running bond, 2026-10-22), paper_figs/out_pnas/direction_dependence_{m3w,v6c}.json | Fig. 3; Table direction_D |
| `cracked_specimens/sent_rows.csv` | runs/eval_fixed/finite_sent/<label>[_degLLL]/, finite_sent_local/voronoi_binsup, paper_figs/out_pnas/data/finite_sent_m3w (seed 424242) | Fig. 3, 5e,f; Table si_kq |
| `cracked_specimens/compact_tension_rows.csv` | runs/eval_fixed/finite_ct_{micro,macro}/<KEY>_degLLL/ (recorded regime labels micro / macro = `production` / `printed` in the data files) | Table si_ct; SI CT roses |
| `cracked_specimens/kq_rose_*.json, compact_tension_*` | kq_rose/kq_rose_stats.json, paper_figs/out_pnas/kq_rose_m3w.json, ct_rose/ | Fig. 3, 5g; SI Fig. S11c; Tables si_kq, si_ct |
| `cracked_specimens/sent_crack_geometry.json` | rescued copy of runs/eval_fixed/crack_geometry.json (locstudy) | Fig. 5e; Table si_mech |
| `cracked_specimens/specimen_figure_*` | paper_figs/si_specimens/data/ | SI specimens figure |
| `scale_transfer/` | paper_figs/data/si/{f7_scale_ladder.csv, s3_summary.csv, s3_per_angle.csv}; runs/eval_fixed/supercell_*/, runs/supercell_rose/; supercell_histories/4x4 + locstudy/4x4 (slimmed); runs/eval_fixed/supercell_small/curves | Fig. 5d; SI Figs. S6, S11a,b; SI scale, roses (b) |
| `knockouts/` | paper_figs/data/si/defect/, runs/eval_fixed/defect_rebaseline/ | SI defects figure; Table defects |
| `reproducibility/crax_womega_seed_*` | paper_figs/seed_cert/ (seed_cert_*.csv/json and the V100 outputs) | SI repeated runs; Tables dirprofile, rosecert |
| `reproducibility/crax_wu_lv_seed_*` | runs/eval_rep_seeds/, runs/validation_v6_final/eval_paired_2pct_steps136x6/, runs/eval_v8_sharp/ | Table seeds |
| `reproducibility/ablation_*` | runs/validation_v6_final/eval_paired_{1p2pct, 2pct_steps136x6, 3pct_steps102x6}/, runs/lv_control_eval/ | Table ablations |
| `verification/wu_nguyen_2018/` | benchmark_canon_20260912/{sent_tension,sent_shear,tpb_wu}_*_crack1.01h{,_pstress}/, sent_tension_check_20261021/, paper_figs/data/wu2018/ | SI Wu-Nguyen figure; Table wu |
| `verification/thin_wall_sweep.json` | paper_figs/data/si/gate_sweep_summary.json | SI thin members; Table thinwall |
| `protocol/` | paper_figs/data/si/protocol_factorial/; runs/validation_v6_final/, runs/validation_ladder/ (paired_stats) | SI ladder figure |
| `inverse_identification/` | inverse_id/L1W_setD4{c,p}_r100s68 (level 1, archived histories), inverse_id/{L1W_cert4, L1S_cert8, L1S_cert4_valley, L1RB_cert4, L1S_cert4_noise5}_r100s68 (level 1, synthetic: `level1_synthetic/` crax_womega_far, solid_far_8, solid_valley, running_bond_far, solid_far_noise5; SI Table inverse_syn), inverse_figs/data/inverse_id (level 2: OBS_L2{S,W}_48, L2{S,W}_ftcov_r100s68_g1, SCAN_L2S_ftcov2d), inverse_figs/data/inverse_blind (BLG_*) | SI inverse figures; Tables inverse, inverse_blind |
| `morphology/` | analysis/morphology (EXPERIMENTS) from bio_study/ | Fig. 5; S17 |
| `printed/` | experiments/instron_20261008_09 (tests of record, Bluehill load records, video gauge tracks at full precision, tracker settings; video_check/crack_paths), specimen_stls/ plate manifests, paper_figs/data/exp, paper_figs/data/ed_crack_crops.npz, runs/eval_fixed/resin_dogbone, crax_regime_rows.json, experiments/photos/*/preview; per-test values and statistics are regenerated by `experiments/printed/` into `experiments/printed/results/` | Fig. 4; SI printed tests |
| `reference_numbers/` | paper_figs/out_pnas/*numbers*.json, fig6_claims.csv, out_si/*numbers*.json, out/{fig2c_ratios.csv, fig3,4,6_numbers.json, fig_exp_numbers.json}, out_ed/ | all figures |

## Zenodo archives

| Archive | Source (development tree) |
|---|---|
| `printed_tensile_videos_<session>` (5), `printed_tensile_videos_preview` | processed videos of the first deposit staging (FFV1 lossless, H.264 previews; not re-encoded) |
| `printed_tensile_tables` | `data/printed/` (load records, full-precision gauge tracks), deposit frame times and calibration images; `tests.csv` regenerated from `data/printed/tests.csv` and `experiments/printed/results/` |
| `printed_tensile_code` | experiments/instron_20261008_09/zenodo (z1-z6) |
| `printed_crack_path_crops` | experiments/instron_20261008_09/video_check/crack_paths/per_test |
| `fabrication_photos` | experiments/photos/{fabrication,solids_fracture}/tiff (six images of the SI fabrication figure, metadata removed) |
| `standard_problem_histories` | benchmark_canon_20260912/bc_controls_*/histories (13 evaluation runs, canonical boundary conditions only) |
| `supercell_damage_histories` | supercell_histories/{4x4,8x8}; locstudy/{4x4,8x8,16x16} (final fields) |
| `compact_tension_fields` | runs/eval_fixed/ct_fields/finite_ct_{micro,macro} (production / printed regime), runs/eval_fixed/ct_masks |
| `simp_komega_supercell_fields` | paper_figs/data/si/simpkom_ladder_raw |
| `optimization_histories` | the run folders of the Designs table (stages `stiffness`, `work`, `peak_load`); physical-density histories of the four Fig. 1e runs and the exact-adjoint and warm-start run folders fetched from the cluster archive |
| `inverse_identification_runs` | inverse_id/ and inverse_blind/ run folders on the cluster (complete, with checkpoints and noise banks), laid out like `data/inverse_identification/` |

## Figure numbering

The main text has five figures. Fig. 5 merges two earlier figures (2026-11-09): the motif study (now Fig. 5a-c, with
the remaining panels in SI Fig. S17; development script `pnas_fig6.py`) and the failure mechanisms, the former Fig. 6
(now Fig. 5d-g, with the remaining panels in SI Fig. S11 and the size ladder in SI Fig. S6; development script
`pnas_fig5.py`). Files written before the merge keep their names: `paper/figures/fig6_mechanisms.py` and
`reference_numbers/fig6_mechanisms.json` hold the failure panels, `paper/figures/fig5_motifs.py` and
`reference_numbers/fig5_motifs_claims.csv` the motif panels. Everywhere else the figure, table and section numbers
are those of the paper.

## Morphology study identifiers

See `analysis/morphology/README.md` ("Identifiers") and `analysis/morphology/provenance/public_ids.json`; the design ids
there are the design keys above.
