# CRAX for agents

This file tells an AI agent how to use CRAX correctly. Read it in full before your first run, and read
[../docs/physics.md](../docs/physics.md) when you need to explain what a number means. The Python interface behind the
commands is in [../docs/api.md](../docs/api.md).

## 1. What CRAX does

CRAX simulates and designs two-dimensional periodic cells of quasi-brittle architected materials:

- **Forward fracture simulation** of a cell under uniaxial macroscopic strain along any direction, on correlated random
  fields of strength and fracture energy (realizations). Output: the macroscopic stress–strain curve through and past the
  peak, the absorbed work and the peak stress.
- **Fracture topology optimization**: find a cell layout that maximizes the lower tail (CVaR) of the absorbed work, for one
  load direction or for random load directions.
- **Evaluation and certification**: direction dependence (roses, swing, $D$) and paired comparisons against reference cells
  under the paper's fixed, converged protocol on held-out realizations.

It does **not** model: three dimensions, compression or crushing (pure compression cannot damage), buckling or contact,
ductile or plastic solids, rate effects, impact or fatigue, uniaxial *stress* or multiaxial loading. It does not return a
material fracture toughness. If a task needs any of these, say so instead of running CRAX.

## 2. Setup

```bash
pip install -e ".[cuda12]"          # GPU (CUDA 12); plain `pip install -e .` for CPU
crax --version
crax simulate agents/examples/simulate_smoke.json   # install check: one coarse deterministic run, CPU seconds
```

`import crax` (and therefore every command) switches JAX to double precision and stops it from preallocating most of
the GPU memory. The `*_smoke.json` examples only check that the install works; their numbers mean nothing.

## 3. Interface conventions

- **Invocation.** `crax <command> input.json`, or `crax <command> -` to read the input from stdin. The result is one JSON
  object on stdout; progress goes to stderr. `--output result.json` also writes the result to a file;
  `--validate-only` checks the input without running.
- **Exit codes.** 0 success; 1 invalid input; 2 runtime failure. On failure stdout carries
  `{"status": "error", "error": {"type", "message", "path"}}`, with `type` one of `validation`, `design_not_found`,
  `out_of_memory`, `runtime` and `path` the JSON path of the offending field.
- **Schemas.** Inputs and outputs are defined in [schemas/](schemas/) (JSON Schema 2020-12):
  `<command>.input.schema.json`, `<command>.output.schema.json`, shared definitions in `common.schema.json`. Unknown
  fields are rejected. Field names inside `model`, `model.material` and `disorder` are those of `crax.Problem`,
  `crax.Material` and `crax.Disorder`.
- **Units.** Code units: lengths in cell widths $L$; stresses in a code stress unit $S$ (the production material has
  $`E = 210\,S`$, $`f_t = 0.32\,S`$); fracture energy in $S \cdot L$; work in $S$ (energy per unit cell volume); strain
  dimensionless; angles in degrees from the cell $x$ axis, in $[0, 180)$. Work and peak stress are per unit cell area
  (the same as per cell for the square cell); "specific" values are further divided by the design's solid fraction. Every
  output repeats its units. Pass `physical_scale` (`cell_width_m`, `youngs_modulus_pa`) to also get SI values
  ([physics.md §2](../docs/physics.md#2-units-and-dimensionless-groups)).
- **Phase-field length.** `model.phase_field_length` is required in every input that has a `model` block (the paper uses
  0.025 $L$). It is never derived from the mesh. `certify` without a `model` uses the paper's model, $`\ell = 0.025\,L`$.
- **Protocols.** `protocol.name` is `certification` (refinement 2 to resolution 200, $\beta = 1024$, 136 load steps × 6
  sweeps to 2 %) or `optimization` (native resolution, the design's own $\beta$, 20 × 2). Overriding any field makes the
  protocol `custom`.
- **Realizations.** `{"set": "certification_uniaxial"}` (seeds 424242–424244 × samples 0–15, 48) and
  `{"set": "certification_rose"}` (seeds 424242–424245 × samples 0–3, 16 per direction) are the paper's held-out sets,
  shared by every square-cell design; `"seeds"` and `"samples"` select a subset (exploratory). `{"set": "deterministic"}`
  has no disorder; `{"set": "fresh", "seed", "count"}` draws new realizations as during optimization.
- **Echo.** Every output contains `resolved_input` (your input with every default filled in), `derived` (characteristic
  length, phase-field length, $\ell/h$, $f_t/E$), `warnings`, `comparable_to_paper` and `runtime` (device, JAX version).
  Store the whole output with your results; it is the record of what was run.
- **Output directories.** With `output.directory`, `evaluate` and `certify` append one row per simulation to
  `rows.jsonl` and skip completed rows when rerun with the same input, so an interrupted run resumes; a directory that
  holds results of a different input is refused. `optimize` checkpoints every iteration and resumes the same way.

## 4. Commands

### `crax simulate`: one design, one direction

```json
{
  "command": "simulate",
  "design": {"name": "crax_womega"},
  "model": {"phase_field_length": 0.025},
  "realizations": {"set": "certification_rose", "samples": [0]},
  "protocol": {"name": "certification"},
  "loading": {"type": "uniaxial_strain", "direction_deg": 30}
}
```

Outputs: `realizations[]` (`work`, `specific_work`, `peak_stress`, `specific_peak_stress`, `strain_at_peak`,
`damage_onset_strain`, `history.strain`, `history.stress`), `summary` (`n`, `mean`, `sd`, `cvar50`, `ci95` per response),
`design` (solid fraction, specific divisor, shapes), `stiffness.pre_damage_modulus`. `output.fields: "final"` saves the
final damage fields. Cost: about 5.5 min per realization on a V100-class GPU under the certification protocol.

### `crax evaluate`: one design, many directions

Runs a design over `directions_deg` (default: the 12-direction rose, $0°$–$`165°`$ in $15°$ steps) and returns
`directions[]` (direction means with intervals, directional Young's modulus) and `rose` (`specific_work` and
`specific_peak_stress`: `D`, `D_ci95`, `swing`, `cv` with `cv_ci95` (noise-corrected coefficient of variation over
directions), `worst_direction_deg`, `worst_direction_mean`, `omnidirectional_mean`, `omnidirectional_cvar50`;
`youngs_modulus.D`). Example: [examples/evaluate.json](examples/evaluate.json). Cost: a full
rose is 192 simulations, about 18 GPU-hours.

### `crax optimize`: design a cell

Runs fracture topology optimization. Defaults reproduce the paper's CRAX-WU recipe: volume fraction 0.35, resolution 100,
20 load steps × 2 sweeps to 2 %, four fresh realizations per iteration, $\mathrm{CVaR}_{0.5}$ of the work,
straight-through gradients, MMA with move limit 0.012, gated continuation of $\beta$ from 1 to 1024, 1000 iterations.
`loading.type` is `uniaxial_strain` (with `direction_deg`), `random_direction` (the CRAX-WΩ recipe) or `worst_load_case`;
`constraints.local_volume` adds the local-volume constraint (CRAX-WU-LV); `recipe_file` runs a recipe file instead
(`crax.load_recipe`). Examples: [optimize_uniaxial.json](examples/optimize_uniaxial.json),
[optimize_random_direction.json](examples/optimize_random_direction.json). The run folder receives `checkpoint.npz`,
`history.json`, `recipe.json` and `design/`, the final design binarized by the support rule (or the 0.5 rule) and ready
for the other commands; the unbinarized variables are kept beside it. The output always says `"certified": false`.
Cost: 30–35 h on one A100 for 1000 iterations, and the paper recipe requests about 38 GB of GPU memory. On smaller
devices set `gradient.sequential_batch: true` (the realizations of a batch are differentiated one at a time: the same
loss and gradient, agreeing to rounding, in about 15 GB) or `gradient.mode: "exact-adjoint"` (about 4 GB, but a
different, exact gradient); reducing `objective.batch_size` or the discretization changes the recipe
([../docs/api.md, Memory and hardware](../docs/api.md#memory-and-hardware)).

### `crax certify`: compare against reference cells

Evaluates a design and its references under the certification protocol on the held-out realizations and returns
paired statistics. `references` is a list of designs or a preset (`paper_uniaxial`, `paper_rose`: the seven canonical
and SIMP references of the paper's tables, in table order); `mode` is `uniaxial`
(along `direction_deg`, 48 realizations) or `rose` (12 directions, 16 realizations). For each reference, `comparisons[]`
gives, in uniaxial mode, `mean_specific_work`, `cvar50_specific_work` and `mean_specific_peak_stress`, each with `rel`
(design / reference − 1), `ci95` (paired bootstrap), `p` (sign flip), `p_holm` (Holm across references) and `won`; in
rose mode, `specific_work` and `specific_peak_stress` with `mean`, `cvar50` and `worst_direction` (whole realizations
resampled and flipped jointly across directions; no interval for the worst direction, whose percentile bootstrap is
biased) and `direction_dependence` (`D_design`, `D_reference`, `delta_D2` with interval, `ratio` with a Fieller-type
interval, one-sided `p` for a smaller $D$, `p_holm`). A reference on another cell shape (the regular hexagon) is
compared unpaired (`"paired": false`). The statistics are computed by the functions of the paper's analysis
(`crax.statistics`, the same random streams; `statistics` sets the resamples and seeds), so the same rows in the same
design order give the paper's numbers exactly. A protocol other than certification
needs `"allow_custom_protocol": true`, and the result is then not a certification. Examples:
[certify_uniaxial.json](examples/certify_uniaxial.json), [certify_rose.json](examples/certify_rose.json). Cost: about 4.4
GPU-hours per design in uniaxial mode and 18 in rose mode; with an output directory, rows already computed for a design
under the same input are reused on a rerun.

## 5. Guardrails

Follow these rules. Each prevents a mistake that changes conclusions.

1. **Compare like with like.** Compare designs only when they share the phase-field length, resolution, protocol (load
   steps, sweeps, strain window), material, interpolation floors and realizations. Check `resolved_input` and `derived`
   of both outputs before you compare. Absolute work changes by 3–16 % when $\ell$ is halved and by up to about 11 %
   between resolutions 100 and 200.
2. **Rank only under the certification protocol.** The optimization protocol (resolution 100, 20 × 2) is for discovery.
   In the paper's test it overstated work by 61 % for a fracture-optimized cell and 127 % for a stiffness-optimal one,
   which inverted their ranking. Never report a ranking, ratio or claim from it; run `crax certify`.
3. **Use held-out realizations.** Certify on `certification_uniaxial` or `certification_rose`, never on the optimization
   stream (seed 12345) or the monitor set (seed 7). Do not pick realizations after seeing results.
4. **Pair and report uncertainty.** Compare designs on the same realizations and report the paired difference with its
   interval and the number of realizations won, not single numbers. A design on a rectangular cell (the regular hexagon)
   has its own realizations and is compared unpaired.
5. **Same hardware for paired comparisons.** Per-realization results agree closely up to the peak but can differ by
   about 1 % after it between GPU models and JAX builds, because the post-peak cascade amplifies rounding differences;
   ensemble means are unbiased. Compute every design of a paired comparison on the same hardware and software, and do not
   pair your rows with rows from the paper or from another machine (`runtime` records the device and JAX version).
6. **Use specific values.** Solid fractions differ (0.350–0.384 for the paper designs); compare per unit solid volume.
7. **Judge each design on its own loading.** A cell optimized along $x$ is judged along $x$; a cell optimized over random
   directions is judged on statistics over all directions.
8. **One run is one sample.** Independent runs of one recipe differ by about 10 % in certified performance. Do not
   present the margin of one run as a property of the recipe; run several seeds (`random_seeds.stream`) if the claim
   needs it.
9. **Respect compute limits.** Run one GPU job at a time. Optimization memory grows with resolution² × load steps ×
   sweeps × batch; the paper recipe requests about 38 GB (about 15 GB with `gradient.sequential_batch`), and optimizing
   at the certification discretization would need about 181 GB. Test a new setting at small size first. Keep double precision. Do not turn on
   `gradient.rematerialize` for gradients you rely on without checking them: it can produce order-one gradient errors.
10. **Keep $\ell/h \ge 2.5$** for results you interpret (resolution ≥ 100 at $`\ell = 0.025\,L`$); the commands warn below
    that.
11. **Do not overwrite.** Write every run to a new `output.directory`; never modify files in `designs/` or `data/`.

## 6. What the results mean, and what they do not

- **Work** (`work`, `specific_work`) is the energy absorbed per unit cell volume up to 2 % macroscopic strain by a single
  periodic cell. It is the optimization objective and a design proxy. It is **not** a fracture toughness and not an
  intensive material property: on supercells of up to 16 × 16 cells, the work per cell fell 1.8- to 3.8-fold and design
  rankings partly changed.
- **Peak stress** is the strength of the cell and is nearly intensive (it changed by at most 1.4 % from 8 × 8 to 16 × 16
  cells). Lead with it when a claim must transfer to larger structures.
- **$K_Q$** from virtual SENT specimens (Python API, `crax.make_specimen`) is the apparent toughness of that specimen
  (8 × 9 cells, crack 0.45 of the width), not $K_{IC}$.
- **$D$** is the noise-corrected standard deviation of the log direction means: roughly the fractional variation between
  directions, 0 when directions differ no more than realizations do. Always quote its interval.
- **Regime.** With the production material ($\ell_{ch}/L = 1.64$) the walls are much thinner than $\ell_{ch}$ and fail by
  strength; conclusions need not carry over to much more brittle materials (for the printed resin
  $\ell_{ch}/L \approx 0.04$).
- **Model scope.** 2D plane strain, small strain, quasi-static, monotonic, uniaxial *strain*; the disorder statistics are
  assumed, not measured.
- **Discretization.** On the square grid, grid-aligned walls are favoured and $\pm30°$ walls are staircased; most of the
  simulated work anisotropy of the regular hexagon is a discretization effect. Check symmetry-equivalent directions of a
  symmetric design before you interpret its rose.

## 7. Recipes

| Task | Recipe |
|---|---|
| Evaluate a design along one direction | [recipes/evaluate_direction.md](recipes/evaluate_direction.md) |
| Compute a 12-direction rose and $D$ | [recipes/rose_and_direction_dependence.md](recipes/rose_and_direction_dependence.md) |
| Optimize a cell for uniaxial or random-direction loading | [recipes/optimize_cell.md](recipes/optimize_cell.md) |
| Certify a design against the canonical cells | [recipes/certify_against_canonical.md](recipes/certify_against_canonical.md) |

## 8. Compute budget

| Task | Setting | Time |
|---|---|---|
| install check | `*_smoke.json` | seconds, CPU |
| one simulation | certification protocol (200, 136 × 6) | about 5.5 min, V100-class GPU |
| uniaxial certification | 48 realizations | about 4.4 GPU-hours per design |
| rose | 12 directions × 16 realizations | about 18 GPU-hours per design |
| optimization | 1000 iterations (100, 20 × 2, batch 4) | 30–35 h on one A100; about 38 GB of GPU memory |

## 9. Designs available

`designs/` holds every design of the paper, addressed by folder name ([../designs/README.md](../designs/README.md)
lists them all). The main ones: `crax_womega`, `crax_mwomega`, `crax_wu`, `crax_wu_lv`, `simp_ku`, `simp_ku_lv`,
`simp_komega`, `running_bond`, `squashed_honeycomb`, `regular_hexagon` (rectangular 100 × 173 cell), `voronoi_foam`.
`crax_mwomega` was optimized at $\ell_{ch}/L = 0.10$; to evaluate it in its own regime, pass that material
(`"material": {"Gc": 5.0176e-5}`).

## 10. How to cite

If CRAX contributes to your work, cite the paper (the repository's [CITATION.cff](../CITATION.cff) has the current
entry):

> J. A. Berkovich and M. J. Buehler. *Isotropic Failure Without Symmetry: Stochastic Fracture Topology Optimization
> Converges on and Rivals Bioinspired Architected Materials.* [arXiv:2611.41498](https://arxiv.org/abs/2611.41498).

When you report CRAX results, state the CRAX version and the protocol (`crax_version` and `resolved_input` of the
output), and say whether the comparison is a certification (`comparable_to_paper`).
