# Reproducing the paper's results

One script per result. Every script builds its physics from `configs/` (material, floors, phase-field length
l = 0.025 L, load program, disorder, realizations) and calls the `crax` package; designs come from `designs/`. Each
script's docstring names the figure or table it produces, its inputs, outputs, cost and quick mode
(`python reproduce/<script>.py --help`). Outputs go to `reproduce/results/<name>/` (not versioned).

Two kinds of scripts:

* **simulation scripts** write per-realization rows in the schema of the matching file in `data/` (GPU; resumable:
  rows already present are skipped);
* **analysis scripts** (`analyze_*.py`, `crack_paths.py`) turn rows into the paper's tables. They default to the
  paper's rows in `data/`, so they reproduce the published numbers on a CPU in seconds, and take `--rows` for new rows.

Every script has `--quick`: tiny grids, one realization, a few load steps, on a CPU in under a minute or two. Quick
numbers only show that the pipeline runs.

```bash
pip install -e ".[cuda12,experiments]"          # experiments: scikit-image for crack_paths.py
bash reproduce/run_all.sh --quick               # CPU smoke test of every script (about 5 min)
bash reproduce/run_all.sh --analysis            # the paper's tables from the rows in data/ (CPU, minutes)
bash reproduce/run_all.sh                       # all evaluations and analyses (GPU, see the cost column)
```

Run one GPU job at a time. Costs are from the original runs (V100/V100S unless stated; SI Table S26 and the run
logs). Memory is GPU memory of the original runs.

## Results

| Result | Script | Command | Cost |
|---|---|---|---|
| Designs (Fig. 2c, SI Table S2): CRAX-WΩ, CRAX-WU, CRAX-WU-LV, CRAX-MWΩ, SIMP-KU, SIMP-KU-LV, SIMP-KΩ and every SI variant | `optimize.py` | `python reproduce/optimize.py --design crax_womega` | CRAX cell 30-35 h on an A100, about 38 GB in one allocation (batch 4); CRAX-MWΩ and the 136 x 6 re-optimizations 10-13 min per iteration; SIMP minutes |
| Standard-problem twins: optimization (Fig. 2a,b) | `optimize.py` | `python reproduce/optimize.py --design standard_problems/vnotch_bending/warm_peak` | 1.4-1.7 h per twin (L40S) |
| Standard-problem twins: evaluation (Fig. 2a,b; Table S9) | `standard_problems.py`, `analyze_standard_problems.py` | `python reproduce/standard_problems.py` | 0.1-0.15 h per twin, about 6 GPU-h for 13 runs |
| Uniaxial certification along x (Fig. 2d,e; Tables S5, S6) | `certify.py`, `analyze_certification.py` | `python reproduce/certify.py` | 5.5 min per realization, 4.4 GPU-h per design, about 40 GPU-h; a few GB |
| Running bond along its bricks, phi = 90 deg (Fig. 2d,e; Tables S5, S6) | `certify.py --angle 90`, `analyze_certification.py` | `python reproduce/certify.py --designs running_bond --angle 90` (shard with `--samples`) | 4.4 GPU-h; about 16 min on 17 GPUs with 2-3 samples each |
| Unbinarized designs (Table S7) | `certify.py --unbinarized`, `analyze_certification.py --unbinarized` | `python reproduce/certify.py --unbinarized` | about 22 GPU-h |
| 12-direction roses, D (Fig. 3; Figs. S7, S8; Tables S14, S15, S16, S38) | `roses.py`, `analyze_roses.py` | `python reproduce/roses.py` | 18 GPU-h per design, about 220 GPU-h for 12 designs |
| Roses at l_ch/L = 0.103 (Table S38, last block) | `roses.py --regime printed`, `analyze_roses.py --regime printed` | `python reproduce/roses.py --regime printed` | about 70 GPU-h (4 designs) |
| Young's-modulus roses (Table S38) | `roses.py --stiffness` | `python reproduce/roses.py --stiffness` | minutes (CPU) |
| Virtual SENT, K_Q (Fig. 3a, Fig. 5e,f; Table S17) | `sent.py`, `analyze_sent.py` | `python reproduce/sent.py` | 50 min per specimen, about 40 GPU-h per design, 360 GPU-h; about 10 GB |
| Virtual compact tension (Figs. S9, S10; Table S18) | `compact_tension.py`, `analyze_compact_tension.py` | `python reproduce/compact_tension.py [--regime printed]` | about 50 min per 4-realization job, 78 jobs, about 65 GPU-h; 15 GB host memory |
| Crack paths (Fig. 5g; Figs. S9d, S11c; SI S10.3) | `crack_paths.py` | `python reproduce/crack_paths.py --fields reproduce/results/compact_tension/fields` | about 10 s per specimen on a CPU |
| Supercell scale ladder (Fig. S6; Fig. 5d, Fig. S11a,b) | `supercells.py`, `analyze_supercells.py` | `python reproduce/supercells.py` | 16 x 16: about 16 h per job (V100; 3 h on H200, about 40 GB), ladder about 170 GPU-h |
| Supercell roses (Fig. S8b) | `supercells.py --angles` | `python reproduce/supercells.py --tilings 4x4 8x8 --angles 0 15 ... 165` | about 350 GPU-h |
| Single-member knockouts (Table S20, Fig. S12) | `knockouts.py`, `analyze_knockouts.py` | `python reproduce/knockouts.py` | about 4 GPU-h per design, 30 GPU-h |
| Exact adjoint vs finite differences (Fig. S4; Tables S10, S11) | `gradient_check.py` | `python reproduce/gradient_check.py [--no-polish]` | about 15 min per state, under 2 GPU-h; about 10 GB |
| CVaR gradient on the batch of Fig. 1a-c (Fig. 1d map) | `batch_sensitivity.py` | `python reproduce/batch_sensitivity.py` | about 2 min (RTX 4000 Ada); about 3 GB |
| Discretization bias (Fig. S2; SI S5) | `discretization_ladder.py`, `analyze_discretization_ladder.py` | `python reproduce/discretization_ladder.py [--panel advantage]` | 3 GPU-h (factorial), 12 GPU-h (advantage) |
| Inverse identification, Levels 1-3 (SI S14; Tables S23-S25; Figs. S14-S16) | `inverse_identification.py` | `python reproduce/inverse_identification.py --level 1` (2, 3) | Level 1 about 1 GPU-h; Level 2 3-8 GPU-h per design; Level 3 about 40 GPU-h (H100) |

The printed specimens (Fig. 4, SI S18) and the morphology study (Fig. 5, SI S17) have their own pipelines in
`experiments/printed/` and `analysis/morphology/`.

## Shared code

`common.py`: repository paths, the readers of `configs/` (`problem_from_config` refuses a configuration without an
explicit `phase_field.phase_field_length`; `protocol_from_config`; `recipe_from_config` = `crax.load_recipe`), quick-mode
reductions, resumable row writer, the design orders that fix the random streams of the paper's statistics.

## Verification

Checked on a CPU (JAX 0.6.2, float64) against the data of the paper:

* **Analysis scripts on the stored rows** reproduce the published statistics: SI Tables S5-S6 (all 137 numbers of each
  `statistics_anchor_*.json`, bit-identical, including bootstrap intervals and Holm-adjusted p values, because the
  random streams and realization orders of the original analysis are kept), S7 (relative values, wins and peaks exact;
  intervals and p values to Monte Carlo error, the original stream was not recorded), S14-S16 (391 numbers of
  `rose_statistics.json`, identical), S38 simulated rows at l_ch/L = 1.64 (D, intervals, contrasts, Holm p identical to
  the 7 digits stored) and at l_ch/L = 0.103 (`--regime printed`, the matched-length rows of 2026-10-22: 140 numbers
  and the Holm p identical to the 7 digits stored; the random draws the original analysis made before this block are
  replayed), S17 (198 numbers, relative difference below 1e-13, including CRAX-MWΩ), S18 (below 2e-14),
  S20 (exact), S9 (every ratio), the scale ladder (176 values within the rounding of `scale_ladder.csv`; the SI's
  1 x 1 / 16 x 16 ratios and advantages over SIMP-KU) and the crack-path statistics (ANOVA and Kruskal-Wallis p, fabric
  fits, Spearman rho identical). `tests/reproduce/test_paper_tables.py` repeats these checks.
* **Inputs rebuilt by the scripts:** the compact-tension masks (1408 x 1472, three designs x three angles and the
  hexagon) are bit-identical to the original masks, the geometry identical to 1e-12; the 96 knockout sites are
  identical; the recipes in `configs/optimization/` (`"crax"` blocks) agree with the original run summaries for the
  seven paper designs (settings a summary does not record, such as the slope cap, come from the run logs).
* **Full-resolution simulations on a CPU against the stored GPU rows:** the protocol factorial at 20 x 2 (resolution 100,
  unbinarized CRAX-WU-LV and SIMP-KU-LV, realization 0) agrees with `data/protocol/factorial_rows.csv` to 6e-6 and
  1e-7 relative; the forward work of gradient-check state S5 (4 realizations, exact-adjoint and straight-through
  forward, 20 x 2) with `data/gradient_checks/exact_adjoint/S5.json` to 4e-11; the homogenized Young's-modulus roses
  (x1 and x2 refinements) of CRAX-WΩ, the squashed honeycomb and running bond give D_E and D_K equal to the 7 stored
  digits; observation 0 of the blind solid set, regenerated from its seed through the K-L sampler and the two-rate
  schedule, reproduces the stored features to 7e-7; the Level-1 model at the true parameters reproduces archived
  CRAX-WΩ history 0 with J_1 = 4e-7 (peak 7e-5, work 8e-4 relative; SI: J_1 = 6.7e-6 at the truth over the four). Protocols at resolution 200 and 136 x 6 take hours per simulation
  on a CPU and are checked on the GPU; there, GPU-to-GPU and CPU-to-GPU differences of about 1e-3 in post-peak work
  per realization are expected (non-associative reductions), the peak agrees much more closely.
* **Quick mode:** every script runs with `--quick` on a CPU (`bash reproduce/run_all.sh --quick`).

Not covered by a script: the damage-spread metrics of Fig. 5e and SI Table S19 (row share, damaged cells, wall
geometry) are stored in `data/cracked_specimens/sent_crack_geometry.json` and `data/reference_numbers/`
(`sent.py` saves the final damage fields they are computed from).
