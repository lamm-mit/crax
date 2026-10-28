# Reproducing the paper

Every figure and number in the paper can be regenerated from this repository at one of four levels. Each level reads
only the outputs of the level below it, so you can stop at the level you need. The script of each result, its inputs,
outputs and cost are listed in [reproduce/README.md](../reproduce/README.md) (simulations and tables) and
[paper/figures/README.md](../paper/figures/README.md) (figures); the printed specimens and the morphology study have
their own pipelines ([experiments/printed/README.md](../experiments/printed/README.md),
[analysis/morphology/README.md](../analysis/morphology/README.md)).

| Level | What it does | Hardware | Cost |
|---|---|---|---|
| 0. Check the install | run the CPU test suite | any CPU | about 10 min |
| 1. Redraw the figures and recompute the tables | figure scripts and analysis scripts read the processed data in `data/` | any CPU | minutes |
| 2. Re-run the evaluations | certify the stored designs in `designs/`, roses, specimens, supercells | one GPU | GPU-hours to GPU-days |
| 3. Re-run the optimizations | regenerate the designs from `configs/optimization/` | one large GPU per run | 30–35 h per run |

The printed-specimen analyses (Fig. 4, SI S18) start from the tensile records and gauge tracks in `data/printed/`
(and, for re-tracking, the processed videos on Zenodo) instead of from simulations; see `experiments/printed/`.

## Setup

```bash
pip install -e ".[cuda12,figures,experiments,dev]"
python scripts/download_data.py      # only for results that need the Zenodo bundle (see data/README.md)
```

Run one GPU job at a time. `import crax` switches JAX to double precision and stops it from preallocating the GPU
memory; do not override either. The paper's results were computed with JAX 0.6.2 (the pinned `jax>=0.6.2,<0.7`);
random realizations depend on JAX's random-number implementation, which is stable within 0.6.x.

The figures are set in GNU FreeSans, which the repository does not ship (GPL with a font exception):
`apt install fonts-freefont-ttf`, or put the TTF files of <https://ftp.gnu.org/gnu/freefont/> in
`paper/figures/fonts/` (or point `CRAX_FONT_DIR` at them). Without it the figures use the default sans-serif font.

## Level 0: check the install

```bash
for d in core cli reproduce; do pytest -m "not gpu" tests/$d; done   # about 10 min on a CPU
bash reproduce/run_all.sh --quick              # every reproduction script at tiny size on a CPU (about 5 min)
```

Each test folder runs in its own process because JAX keeps the compiled solvers of every test: one folder peaks at
about 4.5 GB of host memory, one process over all of `tests/` at more than 7 GB. `-m "not gpu and not slow"` is quicker.

`tests/core/` compares the packaged solver with stored outputs of the original solver (forward solves, gradients,
optimizer iterations, certification, specimens; bitwise identical on the same machine and JAX version),
`tests/cli/` runs the four commands on tiny cases and checks that the statistics of `crax certify` equal those of the
paper's analysis scripts on the paper's rows, and `tests/reproduce/` checks that the analysis scripts reproduce the
published tables from the stored rows. GPU tests (`pytest -m gpu tests`) repeat a subset at production resolution.

## Level 1: redraw the figures and recompute the tables

```bash
python paper/figures/make_all.py               # every figure -> paper/figures/out/ (PDF + 300-dpi PNG), about 2 min
python paper/figures/fig3_direction.py         # or one figure (script per figure: paper/figures/README.md)
bash reproduce/run_all.sh --analysis           # the paper's tables from the stored rows (CPU, minutes)
bash experiments/printed/run_all.sh            # every printed-test number (CPU, about 30 min)
python analysis/morphology/check_paper_numbers.py   # the morphology numbers (after steps 1-7 of its README)
```

| Paper | Figure script (`paper/figures/`) | Data |
|---|---|---|
| Fig. 1 | `fig1_framework.py` | `data/optimization/` (batch, its gradients, continuation), `data/gradient_checks/exact_adjoint/` |
| Fig. 2 | `fig2_certification.py` | `data/standard_problems/`, `data/certification/`, `designs/` |
| Fig. 3 | `fig3_direction.py` | `data/directional/`, `data/cracked_specimens/` |
| Fig. 4 | `fig4_experiments.py` | `experiments/printed/results/`, `data/printed/` |
| Fig. 5 | `fig5_motifs.py` | `analysis/morphology/results/`, `data/morphology/` |
| Fig. 6 | `fig6_mechanisms.py` | `data/scale_transfer/`, `data/cracked_specimens/`, `data/printed/crack_paths.csv` |
| Figs. S1-S21 | `si_fig01_continuation.py` ... `si_fig21_predictions.py` | see paper/figures/README.md |

The figures match the published files: same size and text, pixel differences below 0.1 % (paper/figures/README.md,
Verification). The analysis scripts reproduce the published statistics bit for bit where the original random stream
was recorded (SI Tables S5, S6, S14-S16 and both simulated blocks of S38) and to Monte Carlo error otherwise
(reproduce/README.md, Verification).

## Level 2: re-run the evaluations

All evaluations use the certification protocol of [physics.md](physics.md#13-certification-protocol-and-statistics):
binarized design at $\beta = 1024$, resolution 200, 136 load steps × 6 staggered sweeps to 2 % strain, phase-field
length $`0.025\,L`$ for every design, and the held-out realizations shared by all square-cell designs. Every script reads
its protocol from `configs/evaluation/` and writes rows in the schema of the matching file in `data/` to
`reproduce/results/<name>/`; the `analyze_*.py` script of a result then takes `--rows` to turn the new rows into the
paper's table. Scripts are resumable (rows already written are skipped).

Cost scale: one simulation under this protocol took about 5.5 min on an NVIDIA V100S. GPU-hours and memory below are
those of the original runs (V100/V100S unless stated; SI Table S26 and the run logs).

| Result | Command | Output (schema of) | GPU-hours | GPU memory |
|---|---|---|---|---|
| Uniaxial certification (Fig. 2d,e; SI Tables S5, S6) | `python reproduce/certify.py` | `data/certification/certification_rows.csv` | about 40 (4.4 per design) | a few GB |
| Unbinarized designs (SI Table S7) | `python reproduce/certify.py --unbinarized` | `data/certification/unbinarized_certification_rows.csv` | about 22 | a few GB |
| 12-direction roses and $D$ (Fig. 3, Fig. 2e; SI Tables S14-S16, S38) | `python reproduce/roses.py` | `data/directional/rose_rows.csv` | about 220 (18 per design) | a few GB |
| Roses at $\ell_{ch}/L = 0.103$ (SI Table S38) | `python reproduce/roses.py --regime printed` | `data/directional/rose_rows_printed_regime.csv` | about 70 | a few GB |
| Young's-modulus roses (SI Table S38) | `python reproduce/roses.py --stiffness` | (`direction_dependence_with_stiffness.json`) | minutes on a CPU | - |
| Virtual SENT specimens (Fig. 3a, Fig. 6c,d; SI Table S17) | `python reproduce/sent.py` | `data/cracked_specimens/sent_rows.csv` | about 360 (40 per design) | about 10 GB |
| Virtual compact tension (SI Figs. S8, S9; Table S18) | `python reproduce/compact_tension.py [--regime printed]` | `data/cracked_specimens/compact_tension_rows.csv` | about 65 | about 10 GB (15 GB host) |
| Crack paths (Fig. 6e,f) | `python reproduce/crack_paths.py --fields reproduce/results/compact_tension/fields` | `data/cracked_specimens/compact_tension_crack_paths.csv` | CPU, 10 s per specimen | - |
| Supercells (Fig. 6a,b,g; SI S8) | `python reproduce/supercells.py` | `data/scale_transfer/supercell_rows.csv` | about 170 (16 × 16: 16 h per job) | up to about 40 GB (16 × 16) |
| Supercell roses (SI Fig. S7b) | `python reproduce/supercells.py --tilings 4x4 8x8 --angles 0 15 ... 165` | `data/scale_transfer/supercell_rose_per_angle.csv` | about 350 | - |
| Single-member knockouts (SI S10.2, Table S20) | `python reproduce/knockouts.py` | `data/knockouts/knockout_rows.csv` | about 30 | a few GB |
| Standard fracture problems and twins (Fig. 2a,b; SI S7.2) | `python reproduce/standard_problems.py` | `data/standard_problems/twin_rows.csv` | about 6 (L40S) | a few GB |
| Exact adjoint against finite differences (Fig. 1d inset; SI S7.3) | `python reproduce/gradient_check.py [--no-polish]` | `data/gradient_checks/exact_adjoint/S*.json` | under 2 | about 10 GB |
| CVaR gradient on the batch of Fig. 1a-c (Fig. 1d map) | `python reproduce/batch_sensitivity.py` | `data/optimization/crax_womega_batch_iteration200_sensitivity.npz` | under 0.1 (RTX 4000 Ada) | about 3 GB |
| Discretization bias of the evaluation protocol (SI S5) | `python reproduce/discretization_ladder.py [--panel advantage]` | `data/protocol/factorial_rows.csv`, `paired_advantage.csv` | 3 + 12 | a few GB |
| Inverse identification (SI S14) | `python reproduce/inverse_identification.py --level 1` (2, 3) | `data/inverse_identification/` | 1; 3-8 per design; about 40 (H100) | - |

`bash reproduce/run_all.sh` runs all of them and then the analyses on the new rows (one process at a time).

## Level 3: re-run the optimizations

Each paper design has a run recipe in `configs/optimization/<key>.json`; the exact `crax.Recipe` is stored under the
key `"crax"` and `reproduce/optimize.py` runs it:

```bash
python reproduce/optimize.py --design crax_womega                 # any key of configs/optimization/
python reproduce/optimize.py --design standard_problems/vnotch_bending/warm_peak
```

A production run (1000 iterations at resolution 100, 20 load steps × 2 sweeps, four realizations per iteration) took
30–35 h on one NVIDIA A100 and requests about 38 GB of GPU memory in one allocation (the paper runs used 80 GB GPUs).
On smaller GPUs, `Recipe(sequential_batch=True)` follows the same route in about 15 GB (results agree to rounding);
the exact adjoint needs about 4 GB per iteration but is a different gradient
([api.md, Memory and hardware](api.md#memory-and-hardware)). Runs checkpoint every iteration, including the optimizer
state, and resume bit-for-bit after interruption.

| Design | Config | Cost |
|---|---|---|
| CRAX-WΩ | `configs/optimization/crax_womega.json` | 30–35 h (A100) |
| CRAX-WU | `configs/optimization/crax_wu.json` | 30–35 h (A100) |
| CRAX-WU-LV | `configs/optimization/crax_wu_lv.json` | 30–35 h (A100) |
| CRAX-MWΩ | `configs/optimization/crax_mwomega.json` | 600 iterations of 40 × 12 load steps, 10–13 min each (A100/H200) |
| SIMP-KU, SIMP-KU-LV, SIMP-KΩ | `configs/optimization/simp_ku.json`, `simp_ku_lv.json`, `simp_komega.json` | minutes |
| SI variants (seeds, uniform start, exact adjoint, certification discretization, warm starts, MPΩ) | `configs/optimization/crax_*.json`, `warm_start_beta*.json` | as CRAX-WΩ, or 10–13 min per iteration at 136 × 6 |
| Standard-problem twins (44) | `configs/optimization/standard_problems/<problem>/<variant>.json` | 1.4–1.7 h each (L40S) |

Independent runs of one recipe give different cells whose certified performance differs by about 10 % (SI S11.1), and
GPU floating-point reductions are not bitwise deterministic, so a re-run reproduces the recipe, not the exact cell. To
reproduce the paper's numbers, certify the stored designs in `designs/` (Level 2).

## What to expect

- Figures and tables from Level 1 match the paper.
- Level 2 re-runs on the stored designs reproduce the tabulated ensemble values. Per-realization values agree closely
  up to the peak but can differ by about 1 % after it between GPU models and JAX builds, because the post-peak cascade
  amplifies rounding; ensemble means are unbiased. Compare designs paired on the same hardware. Checked on a CPU at
  reduced protocols against the stored GPU rows: the protocol factorial agrees to 6e-6 relative, the forward work of
  a gradient-check state to 4e-11, and peaks much more closely than post-peak work (reproduce/README.md,
  Verification).
- Level 3 re-runs reproduce the recipe's behavior (continuation, final grey fraction, certified performance within the
  seed-to-seed spread), not the identical design.
