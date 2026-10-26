# Designs

Final design variables of every design reported in the paper, one folder per design. Licensed CC BY 4.0
([`LICENSE`](LICENSE)); the code of the repository is Apache-2.0.

Each `designs/<key>/` holds
- `design.npy`: the design variables the evaluation reads, float64, shape `(nely, nelx)` (row index = y). The
  evaluated structure is the periodic linear-hat filter (r_min = 2.5 elements) followed by the Heaviside projection
  (eta = 0.5, beta = 1024). It is binary for the support-rule designs; for CRAX-MWΩ, CRAX-MPΩ, CRAX-MWΩ_0.6 and CRAX-MPΩ_0.6 it holds the raw
  optimized variables, whose projection at beta 1024 keeps exactly the elements whose final physical density exceeds
  0.5; the CRAX-WU-LV seed runs are evaluated unbinarized at their final beta.
- `metadata.json`: paper name, cell, solid fractions (binary and physical, as in SI Table S3), the divisor used for
  specific values, binarization rule and final beta, evaluation settings (including the phase-field length
  l = 0.025 L), how the design was made, the recipe in `configs/optimization/`, the recorded run label, the checks
  run on the arrays and their SHA-256.
- `unbinarized_variables.npy` (when available): design variables before binarization (end of the optimization, or
  the parametric field of a canonical cell; for the exact-adjoint and warm-start runs the raw variables of the run); `metadata.json` gives the beta at which the unbinarized design was
  evaluated in SI Table "Certification of the unbinarized designs".
- `unbinarized_physical_density.npy` (when the run stored it): physical density at the final beta; thresholding it by
  the binarization rule gives the binary design exactly.
- `evaluated_structure.npy` (SIMP-KU-LV only): the structure the evaluator simulated (solid fraction 0.3504).

`index.json` lists every design; [`standard_problems/`](standard_problems/) holds the fracture-optimized and
stiffness twins of the eight standard problems (Fig. 2a,b). Every array was checked against SI Table S3 and the
binarization rule was re-applied to the unbinarized variables (see `checks` in each `metadata.json`).

## Main-text designs and references

| Key | Paper name | Cell | Binary | Physical | Rule | Recipe |
|---|---|---|---|---|---|---|
| `crax_womega` | CRAX-WΩ | 100 x 100 | 0.3543 | 0.3571 | support (> 0.01) | [`crax_womega.json`](../configs/optimization/crax_womega.json) |
| `crax_wu` | CRAX-WU | 100 x 100 | 0.3519 | 0.3539 | support (> 0.01) | [`crax_wu.json`](../configs/optimization/crax_wu.json) |
| `crax_wu_lv` | CRAX-WU-LV | 100 x 100 | 0.3657 | 0.3679 | support (> 0.01) | [`crax_wu_lv.json`](../configs/optimization/crax_wu_lv.json) |
| `crax_mwomega` | CRAX-MWΩ | 100 x 100 | 0.3501 | 0.3501 | physical density > 0.5 | [`crax_mwomega.json`](../configs/optimization/crax_mwomega.json) |
| `simp_ku` | SIMP-KU | 100 x 100 | 0.3504 | 0.3504 | support (> 0.01) | [`simp_ku.json`](../configs/optimization/simp_ku.json) |
| `simp_ku_lv` | SIMP-KU-LV | 100 x 100 | 0.3528 | 0.3504 | support (> 0.01) | [`simp_ku_lv.json`](../configs/optimization/simp_ku_lv.json) |
| `simp_komega` | SIMP-KΩ | 100 x 100 | 0.3508 | 0.3508 | support (> 0.01) | [`simp_komega.json`](../configs/optimization/simp_komega.json) |
| `running_bond` | running bond | 100 x 100 | 0.384 | 0.384 | support (> 0.01) | parametric |
| `squashed_honeycomb` | squashed honeycomb | 100 x 100 | 0.3506 | 0.3506 | support (> 0.01) | parametric |
| `regular_hexagon` | regular hexagon | 100 x 173 | 0.3545 | 0.3545 | support (> 0.01) | parametric |
| `voronoi_foam` | Voronoi foam | 100 x 100 | 0.3509 | 0.3509 | support (> 0.01) | parametric |

## CRAX-WΩ variants (SI repeated runs, ablations, exact adjoint, optimization fidelity)

| Key | Paper name | Cell | Binary | Physical | Rule | Recipe |
|---|---|---|---|---|---|---|
| `crax_womega_exact_adjoint` | CRAX-WΩ, re-optimized with the exact adjoint | 100 x 100 | 0.3553 | 0.3583 | support (> 0.01) | [`crax_womega_exact_adjoint.json`](../configs/optimization/crax_womega_exact_adjoint.json) |
| `crax_womega_seed2001` | CRAX-WΩ, seed 2001 | 100 x 100 | 0.3537 | 0.3567 | support (> 0.01) | [`crax_womega_seed2001.json`](../configs/optimization/crax_womega_seed2001.json) |
| `crax_womega_seed2002` | CRAX-WΩ, seed 2002 | 100 x 100 | 0.3519 | 0.3536 | support (> 0.01) | [`crax_womega_seed2002.json`](../configs/optimization/crax_womega_seed2002.json) |
| `crax_womega_seed2003` | CRAX-WΩ, seed 2003 | 100 x 100 | 0.355 | 0.3574 | support (> 0.01) | [`crax_womega_seed2003.json`](../configs/optimization/crax_womega_seed2003.json) |
| `crax_womega_uniform_start` | CRAX-WΩ, uniform start | 100 x 100 | 0.3535 | 0.3554 | support (> 0.01) | [`crax_womega_uniform_start.json`](../configs/optimization/crax_womega_uniform_start.json) |
| `crax_womega_certification_steps` | CRAX-WΩ, re-optimized at the certification discretization | 100 x 100 | 0.3503 | 0.3528 | physical density > 0.5 | [`crax_womega_certification_steps.json`](../configs/optimization/crax_womega_certification_steps.json) |
| `crax_wu_certification_steps` | CRAX-WU, re-optimized at the certification discretization | 100 x 100 | 0.3508 | 0.3523 | physical density > 0.5 | [`crax_wu_certification_steps.json`](../configs/optimization/crax_wu_certification_steps.json) |

## Printed-regime designs of the morphology study (SI S17)

| Key | Paper name | Cell | Binary | Physical | Rule | Recipe |
|---|---|---|---|---|---|---|
| `crax_mpomega` | CRAX-MPΩ (peak load, random directions, l_ch/L = 0.10, 2 % window) | 100 x 100 | 0.3502 | 0.3502 | physical density > 0.5 | [`crax_mpomega.json`](../configs/optimization/crax_mpomega.json) |
| `crax_mwomega_0p6` | CRAX-MWΩ_0.6 (work, random directions, l_ch/L = 0.10, 0.6 % window) | 100 x 100 | 0.3501 | 0.3501 | physical density > 0.5 | [`crax_mwomega_0p6.json`](../configs/optimization/crax_mwomega_0p6.json) |
| `crax_mpomega_0p6` | CRAX-MPΩ_0.6 (peak load, random directions, l_ch/L = 0.10, 0.6 % window) | 100 x 100 | 0.3501 | 0.3501 | physical density > 0.5 | [`crax_mpomega_0p6.json`](../configs/optimization/crax_mpomega_0p6.json) |
| `warm_start_beta16` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 16 | 100 x 100 | 0.3504 | 0.3521 | physical density > 0.5 | [`warm_start_beta16.json`](../configs/optimization/warm_start_beta16.json) |
| `warm_start_beta8` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 8 | 100 x 100 | 0.3507 | 0.3527 | physical density > 0.5 | [`warm_start_beta8.json`](../configs/optimization/warm_start_beta8.json) |
| `warm_start_beta4` | printed-resin work recipe warm-started from CRAX-WΩ, beta0 = 4 | 100 x 100 | 0.3449 | 0.3416 | physical density > 0.5 | [`warm_start_beta4.json`](../configs/optimization/warm_start_beta4.json) |

## CRAX-WU-LV seed runs (SI Table "Optimization seeds"; unbinarized)

| Key | Paper name | Cell | Binary | Physical | Rule | Recipe |
|---|---|---|---|---|---|---|
| `crax_wu_lv_replicate` | CRAX-WU-LV recipe, replicate (same seed and configuration) | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_replicate.json`](../configs/optimization/crax_wu_lv_replicate.json) |
| `crax_wu_lv_seed888` | CRAX-WU-LV recipe, seed 888 | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_seed888.json`](../configs/optimization/crax_wu_lv_seed888.json) |
| `crax_wu_lv_seed999` | CRAX-WU-LV recipe, seed 999 | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_seed999.json`](../configs/optimization/crax_wu_lv_seed999.json) |
| `crax_wu_lv_seed777` | CRAX-WU-LV recipe, seed 777 (continuation stalled) | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_seed777.json`](../configs/optimization/crax_wu_lv_seed777.json) |
| `crax_wu_lv_seed888_rerun` | CRAX-WU-LV recipe, seed 888, re-run | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_seed888_rerun.json`](../configs/optimization/crax_wu_lv_seed888_rerun.json) |
| `crax_wu_lv_seed777_rerun` | CRAX-WU-LV recipe, seed 777, re-run | 100 x 100 | - | 0.35 | not binarized | [`crax_wu_lv_seed777_rerun.json`](../configs/optimization/crax_wu_lv_seed777_rerun.json) |

## Standard problems (twins)

`standard_problems/<problem>/<variant>/` with `design.npy`, `physical_density.npy` and `metadata.json`; variants
`warm_work`, `warm_peak`, `uniform_work`, `uniform_peak` (start, objective) and `stiffness_twin`; recipes in
`configs/optimization/standard_problems/`. The variant shown in Fig. 2b has `shown_in_fig2b: true`.

| Problem | Mesh | Variants |
|---|---|---|
| `cantilever_bottom_corner` | 64 x 32 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `precracked_cantilever` | 64 x 32 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `cantilever_top_corner` | 64 x 32 | uniform_work |
| `cantilever_mid_height` | 64 x 32 | stiffness_twin, uniform_work, warm_work |
| `l_bracket` | 48 x 48 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `sent_mixed_mode` | 48 x 48 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `sent_shear` | 48 x 48 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `slot_notch_bending` | 64 x 32 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `unnotched_bending` | 64 x 32 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
| `vnotch_bending` | 64 x 32 | stiffness_twin, uniform_peak, uniform_work, warm_peak, warm_work |
