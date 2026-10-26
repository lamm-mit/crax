# Recipe: optimize a cell for uniaxial or random-direction loading

**Goal.** A periodic cell that maximizes the lower tail ($\mathrm{CVaR}_{0.5}$) of its absorbed work under disorder,
for one load direction (the CRAX-WU recipe) or for random load directions (the CRAX-WΩ recipe).

## Before you start

- A production run is 1000 iterations and takes 30–35 h on one A100. Budget for it, and for certification afterwards
  (4.4 GPU-hours uniaxial, 18 for a rose).
- The result is one sample of the recipe: independent runs give different cells whose certified performance differs by
  about 10 %. Plan several seeds (`random_seeds.stream`) if the conclusion depends on the margin.
- The defaults are tuned for volume fraction 0.35 and the production material. Other settings may need retuning of the
  continuation and move limit; watch the grey fraction and $\beta$ in the history.

## Steps

1. **Smoke test** the setting at small size first ([../examples/optimize_smoke.json](../examples/optimize_smoke.json):
   resolution 40, 6 load steps, 3 iterations). It checks that the input is valid and that the run fits in memory; its
   design means nothing.
2. **Choose the loading.**
   - Uniaxial along a fixed direction: `"loading": {"type": "uniaxial_strain", "direction_deg": 0}`
     ([../examples/optimize_uniaxial.json](../examples/optimize_uniaxial.json)).
   - Random directions: `"loading": {"type": "random_direction"}`; each of the four realizations of every iteration gets an
     independent, uniformly random direction ([../examples/optimize_random_direction.json](../examples/optimize_random_direction.json)).
3. **Choose constraints.** `constraints.volume_fraction` (0.35 in the paper). Add
   `"local_volume": {"radius_elements": 6, "min_density": 0.15}` for a cell without large empty regions (CRAX-WU-LV); in
   the paper it cost about 25 % of peak stress and no work along the optimization direction.
4. **Keep the model explicit:** `"model": {"phase_field_length": 0.025}` plus any material change. If you change the
   material to represent a real one, match $\ell_{ch}/L$ (reported in `derived`), as the paper did for CRAX-MWΩ by lowering
   only the fracture energy, and keep $\ell/h \ge 2.5$.
5. **Run** `crax optimize input.json --output opt.json`. The run checkpoints every iteration into
   `output.directory`; rerun the same command to resume after an interruption.
6. **Check convergence** in `history.json` (or the `final` block of the output): in the paper's 1000-iteration runs
   $\beta$ reached 195 and the grey fraction fell below 0.5 %. A run whose $\beta$ is held back by the slope cap ends greyer: CRAX-WU-LV ended at $\beta = 130$
   with 2.15 % grey.
7. **Certify** `design.path` (the binarized `design/` folder of the run) before comparing it with anything
   ([certify_against_canonical.md](certify_against_canonical.md)): uniaxial designs along their optimization direction,
   random-direction designs on the rose.

## Settings that matter (defaults = paper)

| Field | Default | Note |
|---|---|---|
| `discretization` | resolution 100, 20 steps × 2 sweeps, 2 % | economical and biased; memory grows with resolution² × steps × sweeps × batch (about 38 GB for the paper recipe) |
| `objective.risk` | CVaR, $\alpha = 0.5$, batch 4 | mean of the worst two per iteration |
| `gradient.mode` | `straight-through` | `exact-adjoint` is exact but slower; both are supported for optimization |
| `gradient.rematerialize` | false | saves memory, but can produce order-one gradient errors |
| `optimizer.move_limit` | 0.012 | MMA |
| `projection` | $\beta$: 1 → 1024, ×1.5, ≤ 20 iterations per stage, slope cap 0.5 | |
| `initial_design` | uniform 0.35 with a central dip | the dip breaks the symmetry of the first gradient |

## Pitfalls

- The objective printed during the run is under the optimization discretization and is biased (it overstated work by
  61–127 % in the paper's test). It tracks progress; it is not a result.
- Do not compare an optimized design with others before certification.
- Batch size matters: in the paper, both runs with a batch of one lost to or tied SIMP-KU-LV (the stiffness-optimal cell
  under the same local-volume constraint), whereas all five batch-of-four runs that completed their continuation beat it.
