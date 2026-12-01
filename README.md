<p align="center">
  <img src="docs/assets/crax_logo.png" alt="CRAX logo" width="440">
</p>

# CRAX

<!-- [![CI](https://github.com/lamm-mit/crax/actions/workflows/ci.yml/badge.svg)](https://github.com/lamm-mit/crax/actions/workflows/ci.yml) -->

CRAX (CRack-aware, JAX-based topology optimization) is a differentiable fracture simulator and topology optimizer for
two-dimensional periodic cells of quasi-brittle architected materials. It couples a phase-field cohesive-zone model of
fracture with periodic homogenization on a torus, spatially correlated random fields of strength and fracture energy,
and automatic differentiation through the full, history-dependent softening response. With it you can simulate the
fracture of a cell under uniaxial strain along any direction, optimize a cell for the lower tail (CVaR) of its absorbed
work over many material realizations, and certify finished designs against reference cells under a fixed, converged
protocol. It runs on GPUs in double precision. The model and its limits are described in
[docs/physics.md](docs/physics.md).

## The paper

> J. A. Berkovich and M. J. Buehler. *Isotropic Failure Without Symmetry: Stochastic Fracture Topology Optimization
> Converges on and Rivals Bioinspired Architected Materials.*
> [arXiv:2611.41498](https://arxiv.org/abs/2611.41498); [alphaXiv](https://www.alphaxiv.org/abs/2611.crax-stochastic-fracture-topology-optimization).

This repository is the code and data release of the paper: every figure and number in it can be regenerated from here
(see [Reproduce the paper](#reproduce-the-paper)). It is also a library that people and their agents can use for their
own fracture simulations and optimizations.

## Install

CRAX needs Python 3.10 or newer. Install it from a clone (editable): the designs, run recipes, protocols and the JSON
schemas of the command line live in the repository, next to the package.

```bash
git clone https://github.com/lamm-mit/crax.git
cd crax
pip install -e .              # CPU
pip install -e ".[cuda12]"    # NVIDIA GPU with CUDA 12
```

Optional extras: `[figures]` (paper figure scripts), `[experiments]` (printed-specimen and morphology analyses) and
`[dev]` (tests). `import crax` switches JAX to double precision (single precision cannot resolve the active-set
thresholds and the $10^9$ stiffness contrast of the model) and, unless you set it yourself, stops JAX from
preallocating most of the GPU memory. The paper's results were computed with JAX 0.6.2; random realizations depend on
JAX's random-number implementation, which is stable within 0.6.x.

Run times: a forward simulation of one cell under the certification protocol takes minutes on a GPU (about 5.5 min per
realization on an NVIDIA V100S); a full 1000-iteration optimization takes 30–35 h on one NVIDIA A100. CPU runs are
practical only at small resolution (tests, examples).

## Quickstart

```python
import crax

design = crax.load_design("crax_womega")      # designs/crax_womega: design variables + metadata
```

Certify it under uniaxial strain along 30° on three held-out realizations (sample 0 of each certification seed). The
certification protocol (resolution 200, 136 load steps × 6 staggered sweeps to 2 % strain) is spelled out here with
its phase-field length; it equals `crax.CERTIFICATION_PROTOCOL`:

```python
protocol = crax.CertificationProtocol(problem=crax.Problem(phase_field_length=0.025))
result = crax.certify({"crax_womega": design}, protocol, angles=(30,), samples=[0])
for row in result.rows:   # per unit solid volume: divide by the design's solid fraction
    print(row["seed"], row["work"] / row["specific_divisor"], row["peak_stress"] / row["specific_divisor"])
```

Simulate one fresh realization on the native 100 × 100 grid and keep the stress–strain history:

```python
problem = crax.Problem(phase_field_length=0.025)
loading = crax.Loading.uniaxial(30.0, amplitude=0.02, steps=136, sweeps=6)
fields = crax.realizations(problem, seed=1, n_samples=1)
r = crax.simulate(design, problem, loading,
                  realization=(fields["strength_multiplier"][0], fields["toughness_multiplier"][0]))
print(r.work, r.peak_stress)                  # r.strain, r.reaction: the load history
```

Optimize a cell with the paper's random-direction recipe (CRAX-WΩ; 1000 iterations, 30–35 h and about 38 GB of GPU
memory; reduce `batch_size`, `loading` or `max_iterations` to try it on a smaller device):

```python
recipe = crax.Recipe(problem=crax.Problem(phase_field_length=0.025), load_mode="random_angle")
result = crax.optimize(recipe, output_dir="runs/my_womega")   # checkpoints every iteration, resumes
my_cell = result.design("my_womega")
```

**Memory and hardware.** The paper's optimization route (straight-through gradients, four realizations at once)
requests about 38 GB of GPU memory in one allocation. On smaller devices, `crax.Recipe(sequential_batch=True)`
differentiates one realization at a time with the same loss and gradient (results agree with the paper route to
rounding) in about 15 GB, and `crax.Problem(differentiation="exact-adjoint")` needs about 4 GB per iteration (a
different, exact gradient). Measurements and recommendations: [docs/api.md, Memory and hardware](docs/api.md#memory-and-hardware).

[docs/api.md](docs/api.md) documents the interface. The same operations are JSON-in, JSON-out commands for scripts and
agents ([agents/AGENTS.md](agents/AGENTS.md)):

```bash
crax simulate agents/examples/simulate.json            # one design, one direction, with histories
crax evaluate agents/examples/evaluate.json            # 12-direction rose and direction dependence D
crax optimize agents/examples/optimize_uniaxial.json   # the CRAX-WU recipe
crax certify  agents/examples/certify_uniaxial.json    # paired comparison with the canonical cells
```

Every problem and protocol takes the phase-field length explicitly. Absolute work depends on it, so designs are
comparable only at the same phase-field length, resolution and protocol ([docs/physics.md](docs/physics.md#16-known-pitfalls)).

## Repository map

```
crax/                    the library: mesh and periodic cell, SIMP interpolation, PF-CZM fracture model, staggered
                         solve, periodic homogenization and loading, disorder fields (Karhunen-Loeve), objectives and
                         risk measures (work, CVaR), differentiation (exact adjoint, straight-through), filters and
                         projection, optimizer (MMA, continuation), evaluation and certification, specimens (SENT,
                         CT, dogbone, supercell), design I/O, JSON command line (crax/cli.py)
tests/                   pytest suite (CPU; GPU tests are marked "gpu")
designs/                 final paper designs and canonical reference cells, one folder per design
configs/                 run recipes of every paper design and the evaluation protocols (JSON)
data/                    small processed data behind each figure and table; data/README.md, MANIFEST
scripts/download_data.py fetches the Zenodo bundle (raw histories, videos, checkpoints)
reproduce/               one script per paper result
paper/figures/           scripts of main Figs. 1-5 and the SI figures, reading data/
experiments/printed/     printed specimens: STL and mask generation, build tray, video gauge strain, statistics
analysis/morphology/     morphometric descriptors, image embeddings, blind-rater protocols (SI S17)
agents/                  instructions, recipes, JSON schemas and examples for AI agents
docs/                    physics.md (model, units, assumptions), api.md, reproducing.md, provenance.md
```

Design folders use the paper's names:

| Folder | Paper name |
|---|---|
| `crax_womega` | CRAX-WΩ (optimized over random load directions) |
| `crax_mwomega` | CRAX-MWΩ (CRAX-WΩ recipe at $\ell_{ch}/L = 0.10$) |
| `crax_wu` | CRAX-WU (optimized under uniaxial strain) |
| `crax_wu_lv` | CRAX-WU-LV (CRAX-WU with the local-volume constraint) |
| `simp_ku`, `simp_ku_lv`, `simp_komega` | stiffness-optimal baselines SIMP-KU, SIMP-KU-LV, SIMP-KΩ |
| `running_bond`, `squashed_honeycomb`, `regular_hexagon`, `voronoi_foam` | canonical reference cells |

[docs/provenance.md](docs/provenance.md) maps internal run labels to these names.

## Reproduce the paper

Each result has one script in [reproduce/](reproduce/) that regenerates its data and one figure script in
[paper/figures/](paper/figures/) that draws it from the processed data in [data/](data/); their READMEs list every
script ([reproduce/README.md](reproduce/README.md), [paper/figures/README.md](paper/figures/README.md)).
[docs/reproducing.md](docs/reproducing.md) gives the compute cost of each level and the order in which to run things.

| Result | Figure script (`paper/figures/`) | Data | Regenerate the data | Compute |
|---|---|---|---|---|
| Fig. 1 Framework; SI Fig. S4 gradient check (SI S7.3) | `fig1_framework.py`, `si_fig04_gradient_check.py` | `data/optimization/`, `data/gradient_checks/` | `reproduce/gradient_check.py` | < 2 GPU-h |
| Fig. 2a,b Standard fracture problems (SI S7.2) | `fig2_certification.py` | `data/standard_problems/`, `designs/standard_problems/` | `reproduce/standard_problems.py`, `analyze_standard_problems.py` (twins: `optimize.py`) | about 6 GPU-h (twins 1.4-1.7 h each) |
| Fig. 2c Designs (SI Tables S1-S3) | `fig2_certification.py` | `designs/`, `configs/optimization/` | `reproduce/optimize.py --design <key>` | 30-35 h per CRAX design (A100) |
| Fig. 2d,e Uniaxial certification (SI Tables S5, S6), running bond also at phi = 90 deg | `fig2_certification.py` | `data/certification/` | `reproduce/certify.py` (`--designs running_bond --angle 90`), `analyze_certification.py` | about 40 + 4.4 GPU-h |
| Fig. 3 12-direction roses, $D$, SENT toughness; SI Figs. S9, S10 compact tension (SI S9) | `fig3_direction.py`, `si_fig09_cracked_specimens.py`, `si_fig10_compact_tension_roses.py` | `data/directional/`, `data/cracked_specimens/` | `reproduce/roses.py`, `sent.py`, `compact_tension.py` and their `analyze_*.py` | about 220 + 360 + 65 GPU-h |
| Fig. 4 Printed lattices in tension (SI S18) | `fig4_experiments.py` | `data/printed/` (inputs), `experiments/printed/results/` | [`experiments/printed/`](experiments/printed/) | CPU, about 30 min |
| Fig. 5 Motif classes and how the designs fail; SI Figs. S11, S17 (SI S10, S17) | `fig5_motifs_failure.py`, `si_fig11_mechanisms.py`, `si_fig17_motifs.py` | `analysis/morphology/results/`, `data/morphology/`, `data/scale_transfer/`, `data/cracked_specimens/`, `data/knockouts/` | [`analysis/morphology/`](analysis/morphology/), `reproduce/supercells.py`, `crack_paths.py`, `knockouts.py` and their `analyze_*.py` | about 170 + 30 GPU-h |
| SI S5 Discretization bias of the evaluation protocol | `si_fig02_ladder.py` | `data/protocol/` | `reproduce/discretization_ladder.py`, `analyze_discretization_ladder.py` | about 15 GPU-h |
| SI S11, S13 Repeated runs, exact-adjoint re-optimization | `si_fig07_direction_forest.py`, `si_fig08_roses.py`, `si_fig13_exact_adjoint.py` | `data/reproducibility/`, `data/directional/`, `designs/crax_womega_*` | `reproduce/optimize.py`, `roses.py` | 30-35 h per run |
| SI S14 Inverse identification | `si_fig14_inverse_level1.py` to `si_fig16_inverse_blind.py` | `data/inverse_identification/` | `reproduce/inverse_identification.py --level 1` (2, 3) | about 1 to 40 GPU-h per level |

`python paper/figures/make_all.py` redraws every figure from the repository data on a CPU in about two minutes; the
analysis scripts (`bash reproduce/run_all.sh --analysis`) recompute the paper's tables from the stored rows in minutes.
GPU costs are those of the original runs (NVIDIA V100/V100S unless stated); run one GPU job at a time.

**Fonts.** The figures are set in GNU FreeSans, which this repository does not ship (it is GPL-licensed, with a font
exception). Install it with `apt install fonts-freefont-ttf`, or unzip the TTF files of
<https://ftp.gnu.org/gnu/freefont/> into `paper/figures/fonts/` (or point `CRAX_FONT_DIR` at them); without it the
figures fall back to the default sans-serif font, with a warning ([paper/figures/README.md](paper/figures/README.md)).

## For agents

AI agents should start at [agents/AGENTS.md](agents/AGENTS.md). It describes the JSON command line (`crax simulate`,
`evaluate`, `optimize`, `certify`), the input and output schemas, the guardrails that keep comparisons valid, and task
recipes.

## Data

Small data (final designs, run configurations, processed tables for every figure) live in this repository. Raw
simulation histories, optimization checkpoints and the processed tensile-test videos are archived on Zenodo
([10.5281/zenodo.23674660](https://doi.org/10.5281/zenodo.23674660)). Download
instructions are in [data/README.md](data/README.md), and `python scripts/download_data.py` fetches the bundle. The code
is archived here only: the version used for the paper is the tagged release v1.0.4.

## License

- Code: Apache License 2.0 ([LICENSE](LICENSE)).
- Data in `data/` and designs in `designs/`: Creative Commons Attribution 4.0 International (CC BY 4.0;
  [data/LICENSE](data/LICENSE), [designs/LICENSE](designs/LICENSE)).

## Citation

If you use CRAX, please cite the paper ([CITATION.cff](CITATION.cff)):

```bibtex
@article{berkovich_crax,
  title   = {Isotropic Failure Without Symmetry: Stochastic Fracture Topology Optimization Converges on and Rivals
             Bioinspired Architected Materials},
  author  = {Berkovich, Jaime A. and Buehler, Markus J.},
  journal = {arXiv preprint arXiv:2611.41498},
  eprint  = {2611.41498},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2611.41498},
  year    = {2026}
}
```

## Acknowledgements

The authors acknowledge the MIT Office of Research Computing and Data for providing high performance computing
resources. J.A.B. was supported by the Department of Defense through the National Defense Science and Engineering
Graduate (NDSEG) Fellowship Program.

## How this code was developed

The CRAX code was written with agentic AI coding tools under the authors' direction, starting from the authors' JAX
notebook prototypes. OpenAI Codex generated the core solver: the phase-field cohesive-zone damage update and staggered
solve, the straight-through estimators, the CVaR aggregation, the Karhunen–Loève disorder fields and the MMA driver.
Claude (Anthropic), run in Claude Code, was used to write the periodic-cell formulation, the exact adjoint of the projected
damage update, the periodic disorder fields, random-direction optimization, the benchmark set-ups and all later changes
to the code, as well as the analysis, statistics and figure scripts and the video gauge-strain tracking of the tensile
tests. This public release (the split of the solver into modules, the command line, the documentation) was also prepared
with Claude Code, and regression tests check that it reproduces the outputs of the original solver. The authors verified
the code against finite differences and literature benchmarks, and reviewed and take responsibility for all of it. The
paper's Methods section "Use of generative AI" gives the full statement.
