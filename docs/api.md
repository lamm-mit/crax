# Python API

`crax` is the library behind every number of the paper. This page describes its public interface: what you import
from `crax` directly. Everything is double precision (importing `crax` enables 64-bit floats in JAX). Units are code
units: lengths in cell widths `L` (the unit cell is `(0, 1)^2`), stresses in the stress unit of the material
(production material `E = 210`, `f_t = 0.32`), fracture energy in stress x length. The physics is in
[physics.md](physics.md); how the paper's results are regenerated is in [reproducing.md](reproducing.md).

```python
import crax
```

## Configuration

All settings are frozen dataclasses whose defaults are the paper's production values (SI Table S1). They round-trip
through JSON with `crax.to_dict` / `crax.from_dict(cls, d)`, `crax.save_json(obj, path)` /
`crax.load_json(cls, path)`; unknown keys raise `TypeError`.

| Class | Holds | Paper defaults |
|---|---|---|
| `Material` | `E, nu, Gc, ft`; floors `E_min_ratio, Gc_min_ratio, ft_min_ratio`; `simp_exponent` | 210, 0.3, 8e-4, 0.32; 1e-9, 0.05, 0.02; 3 |
| `Problem` | grid `nelx, nely, width`; `specimen`; `material`; `phase_field_length`; `residual_stiffness`; `damage_newton_iterations`; `differentiation`; `filter_radius`; `projection_threshold`; `local_volume_radius`; `grip_elements`; `remat_load_steps`; `cg_maxiter` | 100 x 100 periodic cell, `l = 0.025`, `k_res = 1e-9`, 4 Newton iterations, straight-through, `r_min = 2.5` elements, `eta = 0.5` |
| `Loading` | `amplitude` (final macroscopic strain of a cell, displacement of a finite specimen), `steps`, `sweeps`, `direction` (Voigt `(exx, eyy, gxy)`) | 2 % strain, 136 x 6, along x |
| `Disorder` | lognormal strength and toughness: `correlation_length`, `strength_cov`, `toughness_cov`, `cross_correlation`, `energy_fraction`, `max_modes`, `periodic` | 0.15, 0.25, 0.25, 0.75, 0.99, 256, periodic |
| `Recipe` | one optimization: `problem`, `loading`, `disorder`, objective, risk, constraints, continuation, MMA | the CRAX-WU recipe (below) |
| `CertificationProtocol` | `problem` (material, floors, `l`), `loading`, `disorder`, `refinement`, `beta`, `seeds`, `samples`, `reference_grid` | 2 x refinement, beta 1024, 136 x 6 to 2 %, seeds 424242-424244 x 16, 400-column reference grid |

Named instances: `crax.OPTIMIZATION_LOADING` (20 x 2 to 2 %), `crax.CERTIFICATION_LOADING` (136 x 6 to 2 %),
`crax.CERTIFICATION_PROTOCOL`, `crax.ROSE_PROTOCOL` (seeds 424242-424245 x 4) and `crax.ROSE_ANGLES` (0-165 degrees in
15-degree steps).

**The phase-field length is a model parameter.** `Problem.phase_field_length` is the PF-CZM regularization length
`l` in cell widths and is never derived from the mesh: 0.025 is 2.5 elements at resolution 100 and 5 at the
certification resolution 200. Every comparison in the paper uses `l = 0.025`; halving it raises the work of the
canonical and SIMP cells by 3-12 %.

**Load directions.** `crax.load_direction(spec, decimals=None)` accepts a preset (`"uniaxial_x"`, `"uniaxial_y"`,
`"shear"`, `"biaxial"`), an `"exx,eyy,gxy"` string, a 3-tuple, or an angle in degrees, which gives the rotated uniaxial
strain `(cos^2 phi, sin^2 phi, 2 sin phi cos phi)`. `Loading.uniaxial(phi)` builds a load program along `phi`. The
paper's 12-angle roses used directions rounded to 6 decimals (`decimals=6`; `certify` does this for you).

**Differentiation.** `Problem.differentiation` is `"straight-through"` (the optimization of the paper designs: the
projected damage update is unrolled and only the backward passes of the max, positive-part and clip operations are
smoothed with temperature `ste_temperature = 1e-3`) or `"exact-adjoint"` (complementarity polish of the damage solution,
`adjoint_polish_sweeps = 4`, and the implicit adjoint on the inactive set, with the active set frozen). The polish
changes forward work by about 0.1 %; certification uses the straight-through (unpolished) forward solve.

### Recipes

`Recipe()` is the CRAX-WU recipe: work objective, `CVaR_0.5` over 4 fresh realizations per iteration (optimization seed
12345), normalization by the work of a fixed monitor realization (4 monitor realizations, seed 7, evaluated every 10
iterations), volume fraction 0.35, grey penalty 0.04, MMA with `move_limit = 0.012`, gated continuation of `beta` from
1 by 1.5 up to 1024 (gate: 8-20 iterations per stage, design change below 5e-3, volume within 5e-3, slope cap 0.5),
1000 iterations with convergence stopping after 150, final projection at beta 64. The other paper recipes differ in a
few fields:

```python
womega = crax.Recipe(load_mode="random_angle")                       # CRAX-WΩ
wu_lv = crax.Recipe(local_volume_min=0.15)                            # CRAX-WU-LV (radius 6, p 16, weight 20)
mwomega = crax.Recipe(load_mode="random_angle", max_iterations=600,    # CRAX-MWΩ (l_ch/L = 0.10)
                      problem=crax.Problem(material=crax.Material(Gc=5.0176e-5), remat_load_steps=True),
                      loading=crax.Loading(amplitude=0.02, steps=40, sweeps=12))
simp_ku = crax.Recipe(objective="stiffness", batch_size=1, resample=False, monitor_samples=1, validation_every=1)
```

The exact recipe of every paper design is in `configs/optimization/`; `crax.load_recipe(path)` reads such a file
(the `to_dict` form, or a descriptive config that carries it under the key `"crax"`), and
`crax.config.recipe_from_run_summary(summary, ...)` converts the `summary.json` of an original run (its docstring lists
the settings a summary does not record: material overrides, move limit, load mode, optimization seed, slope cap).

## Designs

```python
design = crax.load_design("crax_womega")      # a key of designs/, a folder, or a .npy file
design.x, design.beta, design.name             # (nely, nelx) design variables, projection sharpness, key
design.solid_fraction, design.specific_divisor # mean of x; divisor of specific values (metadata or solid fraction)
crax.save_design(crax.Design(x, beta=1024.0, name="mine"), "designs/mine")
rho = crax.physical_density(design)            # filter + projection at design.beta on the native grid
binary = crax.binarize_support(rho_final_beta, threshold=0.01)   # the paper's support rule
```

A design folder holds `design.npy` (float64, row index = y) and `metadata.json` (at least
`evaluation.projection_beta`; paper designs add solid fractions, binarization rule and provenance). The
regular-hexagon cell is `100 x 173`.

## Simulation

```python
problem = crax.Problem()                                  # paper periodic cell; grid taken from the design
loading = crax.Loading.uniaxial(30.0, amplitude=0.02, steps=136, sweeps=6)
fields = crax.realizations(problem, seed=424242, n_samples=4)          # fresh periodic realizations
r = crax.simulate(design, problem, loading,
                  realization=(fields["strength_multiplier"][0], fields["toughness_multiplier"][0]))
r.strain, r.reaction            # load history (amplitude e_n, reaction R_n)
r.work, r.peak_stress, r.strain_at_peak, r.damage_onset_strain, r.max_damage, r.damage
```

- `simulate(design, problem, loading, realization=None, beta=None, history=False, solver=None)` filters and projects
  the design variables at `beta` inside the solve (as in optimization, supercells and finite specimens).
  `realization` is None (deterministic), a `(strength, toughness)` pair of element-order vectors or `(nely, nelx)`
  grids, or a one-realization dict. `history=True` keeps every field history in `r.response`.
- `simulate_density(density, problem, loading, realization=None, solver=None)` solves a physical density grid without
  filter or projection: the forward solve of the certification protocol.
- For a periodic cell the reaction is `R = |Omega| sigma_bar : eps_hat` (homogenized stress along the load direction
  times the cell area), so work and peak stress are per unit cell; divide by `width * height` for per-area values of a
  rectangular cell, and by `design.specific_divisor` for specific values.
- `stiffness(design, problem, direction)` is the pre-damage modulus `|R(e_1)| / e_1` (the SIMP objective);
  `homogenized_stiffness(design, problem)` the 3 x 3 homogenized stiffness `C` of the undamaged cell (per unit area) and
  `directional_modulus(C, phi, kind="stress" | "strain")` the uniaxial-stress Young's modulus `1 / (u' C^-1 u)` or the
  uniaxial-strain modulus `v' C v`.
- Pass `solver=crax.make_solver(problem_with_grid, loading)` to reuse one compiled solver for many realizations.

## Certification

```python
result = crax.certify({"crax_wu": crax.load_design("crax_wu"),
                       "running_bond": crax.load_design("running_bond")},
                      crax.CERTIFICATION_PROTOCOL, angles=(0,))
a = result.values("crax_wu", "work", specific=True)          # 48 realizations, ordered by (seed, sample)
b = result.values("running_bond", "work", specific=True)
crax.paired_comparison(a, b)    # {"mean": {"rel", "ci", "p"}, "cvar50": {...}, "won", "n"}
```

`certify(designs, protocol=None, angles=(0,), direction=None, samples=None, progress=None)` runs the paper's protocol:
physical density at `protocol.beta` (1024) on the native grid with the periodic filter (`r_min = 2.5`), `2 x 2` block
replication, `136 x 6` load steps to 2 % strain, held-out realizations `seeds x samples` defined on the reference grid
and spectrally truncated to the evaluation grid (square cells share realizations; the `100 x 173` hexagon gets its own
reference grid of `round(400 * 173 / 100)` rows). Rows: `design, angle, direction, seed, sample, work, peak_stress,
strain_at_peak, final_max_damage, damage_onset_strain, cell_area, solid_fraction, physical_fraction,
specific_divisor, nx, ny`. `samples=[i, ...]` evaluates a subset of sample indices; the realizations are still drawn
with `protocol.samples` per seed, so the rows equal those of the full run. Roses: `crax.certify(designs,
crax.ROSE_PROTOCOL, angles=crax.ROSE_ANGLES)` and `crax.direction_dependence(Y)` on the `(12, 16)` array of direction
values (returns `D` with its bias-centred bootstrap interval, the swing and the worst direction).

`protocol.beta` is the projection sharpness of the evaluated density (1024: the binarized design); a falsy value
(`beta=0.0`) evaluates each design at its own `design.beta` instead, which the certification of the unbinarized
designs (SI Table S7) and the protocol factorial use.

Statistics (`crax.statistics`): `paired_comparison`, `unpaired_comparison` (rectangular hexagon), `holm`, `cvar50`,
`direction_dependence`, and the rose statistics of the paper's analysis: `rose_profile` (direction means, worst
direction, swing, noise-corrected cv with interval, `CVaR_0.5` over all simulations), `omnidirectional_comparison`
(design against reference over a rose, whole realizations resampled and sign-flipped jointly across directions) and
`direction_dependence_contrasts` (`D` of several designs on one shared bootstrap, `D^2_ref - D^2_design` with a
one-sided p and the ratio `D_design / D_ref` with a Fieller-type interval). All take an explicit
`numpy.random.Generator`; the paper's tables used `numpy.random.default_rng(20261009)` shared across references in
table order and `default_rng(20261012)` for `D`. `reproduce/analyze_certification.py`, `reproduce/analyze_roses.py`
and the `crax certify` command call these same functions, so the command reproduces the paper's numbers from the
paper's rows (`tests/cli/test_paper_statistics.py`).

The realizations themselves: `crax.certification_fields(seed, n_samples, nx, ny=None, reference_grid=400)` returns the
strength and toughness grids `(n, ny, nx)`.

## Optimization

```python
result = crax.optimize(crax.Recipe(load_mode="random_angle"), output_dir="runs/womega",
                       progress=lambda row: print(row["iteration"], row["beta"], row["batch_mean_objective"]))
design = result.design("my_womega")       # final design variables at the final beta
result.history, result.termination, result.optimized_beta, result.physical_density
```

`optimize(recipe=None, output_dir=None, progress=None, max_iterations=None, resume=True)`. With `output_dir`, a
checkpoint (`checkpoint.npz`, `history.json`) is written after every iteration and an interrupted run resumes
bit-for-bit; checkpoints of the original runs can be continued the same way. History rows hold `beta`, the continuation
decision and its reason, the loss and objective of the iteration's batch of realizations (`loss`, `batch_loss`,
`batch_mean_objective`, `batch_sample_objective`), volume, grey fraction, design and density changes, the MMA dual
variable and, every `validation_every` iterations, the monitor-set evaluation. GPU memory needs and the low-memory
options are in [Memory and hardware](#memory-and-hardware). Finite specimens (`recipe.problem.specimen`, e.g.
`"cantilever_bottom"`) keep their pads, grips and notches fixed (`crax.design_masks`).

### Memory and hardware

In short: the paper route (straight-through, batch of four realizations at once) requests about 38 GB of GPU memory;
the same route one realization at a time (`Recipe(sequential_batch=True)`, same loss and gradient, agreeing to
rounding) needs about 15 GB; the exact adjoint (`Problem(differentiation="exact-adjoint")`) about 4 GB per iteration.

The reverse pass of the paper recipe stores the unrolled projected-Newton iterations of every load step, sweep and
realization of the batch, so its memory grows with `batch_size x steps x sweeps x elements`. Two options lower it:

- `Recipe(sequential_batch=True)` differentiates the realizations of the batch one at a time and averages the
  gradients of the worst `ceil(alpha B)` (the batch CVaR). It computes the same loss and gradient as the vectorized
  batch, on the same realizations; the results agree to rounding (relative differences of a few `1e-9`, from the
  conjugate-gradient stopping tolerance), so a long run follows the paper's route but is not bit-identical to it.
- `Problem(differentiation="exact-adjoint")` replaces the unrolled backward pass by one adjoint solve per damage
  solve. It is a different algorithm: the exact gradient instead of the straight-through estimate, and a polished
  forward damage solution (forward work changes by about 0.1 %), so the design trajectory differs. The SI
  re-optimization of CRAX-WΩ used it (it ties the paper design). It combines with `sequential_batch`.

Measured on one NVIDIA RTX 4000 Ada (20 GB), CRAX-WΩ recipe (100 x 100, 20 x 2 to 2 %, batch 4, `CVaR_0.5`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`); time of a steady iteration (iteration 2 of 3; the first adds 25-45 s of
compilation, and monitor evaluations every 10 iterations add about 8 s):

| Route | `differentiation`, `sequential_batch` | Peak memory (JAX allocator / device, above idle) | Time per iteration |
|---|---|---|---|
| (a) paper route | straight-through, False | out of memory: requests 37.7 GB in one allocation | (needs a 48-80 GB GPU) |
| (b) | exact-adjoint, False | 4.0 / 4.3 GiB | 17 s |
| (c) | straight-through, True | 8.8 / 15.0 GiB | 37 s |
| (d) | exact-adjoint, True | 0.8 / 1.3 GiB | 36 s |

| GPU memory | Recommended |
|---|---|
| 48 GB or more (A100/H100 80 GB, as in the paper) | (a): the paper designs were optimized on this route |
| 16-40 GB | (c): same mathematics as (a), about 2.2 times the work per iteration (1000 iterations: about 10 h on the RTX 4000 Ada) |
| below 16 GB, or CPU | (b), or (d) below 5 GB: exact-adjoint optimization, a different (exact) gradient |

Do not use `Problem(remat_load_steps=True)` to save memory: the recomputed forward pass rounds differently from the
first one, and the active-set thresholds of the damage solve amplify that into gradient errors of order one (found
against finite differences). It is kept only to reproduce CRAX-MWΩ, whose run used it. Memory also grows with the grid
and with the load program (steps x sweeps), so finer discretizations need the sequential batch or the exact adjoint
on smaller devices.

## Specimens

```python
sent = crax.make_specimen("sent", design.x, beta=1024.0, tiling=(8, 9), angle=30.0,   # SI Section S9
                          loading=crax.Loading(amplitude=0.09, steps=68, sweeps=6))
fields = sent.realizations(seed=424242, n_samples=4)                  # 256 * 72 = 18432 modes on the block
response = sent.simulate(fields["strength_multiplier"][0], fields["toughness_multiplier"][0])
supercell = crax.make_specimen("supercell", design.x, tiling=(4, 4),
                               loading=crax.Loading(amplitude=0.02, steps=68, sweeps=6))
```

`make_specimen(kind, design_x, beta=1024.0, problem=None, loading=None, tiling=(1, 1), angle=0.0, mask=None,
ct_geometry=None, crack_fraction=0.45, crack_band=0.51, disorder=None, grip_elements=50, ct_options=None)` builds
`"supercell"` (periodic tiling, element size and `l` unchanged, fresh realizations with `max(256, 256 n_x n_y)` modes),
`"sent"` and `"tension"` (the cell tiled and rotated in a finite block with solid grips, or a precomputed specimen
`mask` such as a dogbone raster) and `"ct"` (compact tension from a mask and its geometry, pin-loaded bearing arcs,
multigrid displacement solver; `ct_options` passes `a_over_w` (0.5), `arc_deg` (half-angle of the pin bearing arcs,
15 degrees as in every CT specimen of the paper), `crack_rows` (1), `bearing_delta` (0.3 cell) and `bearing_factor`
(100) to `crax.specimens.configure_compact_tension`). Without `loading`, `sent`, `supercell` and `ct` get the paper's
load program (`crax.specimens.PAPER_SPECIMEN_LOADING`: SENT 0.09 in 68 x 6, supercell 2 % in 68 x 6, compact tension
0.24 in 96 x 6; the 8 x 5 regular-hexagon SENT block used 0.087); `tension` needs an explicit `loading`. The values
of every paper specimen are in `configs/evaluation/` (`sent.json`, `supercell.json`, `compact_tension.json`,
`printed_regime_dogbone.json`). `Specimen.simulate` returns the solver's response dict (`displacements`,
`reactions`, `absorbed_work`, `peak_reaction`, `final_damage`, ...). The finite angle convention: the load is along
the raster rows, so the cell x axis lies across the load at `angle = 0`; the periodic direction is
`phi = (angle - 90) mod 180`.

Standard problems (the fracture-optimized twins and the literature plates) are `Problem.specimen` values:
`notched_bending`, `vnotched_bending`, `unnotched_bending`, `cantilever_top`, `cantilever_mid`, `cantilever_bottom`,
`cantilever_precracked`, `sent_shear`, `sent_mixed`, `l_bracket`, `wu_sent_tension`, `wu_sent_shear` (see
`crax.specimens`). `crax.make_solver(problem, loading)` returns their configured solver; `simulate`,
`simulate_density` and `optimize` accept them directly. `Material.plane_stress_equivalent()` gives the constants that
make the plane-strain solver reproduce plane stress (the Wu and Nguyen reproductions).

## Lower level

Modules for users who need the internals (these interfaces may change between minor versions):

| Module | Content |
|---|---|
| `crax.mesh` | Q4 shape functions, quadrature, open and periodic (torus) meshes |
| `crax.fracture` | PF-CZM degradation, crack density, Rankine drive, plane-strain elasticity |
| `crax.solver` | `FractureSolver`: material interpolation, filters, staggered solves, load histories (finite specimens) |
| `crax.homogenization` | `PeriodicCellSolver`: affine load, fluctuation solve, macroscopic reaction and stress |
| `crax.linalg` | matrix-free operators, Jacobi-preconditioned CG with implicit differentiation |
| `crax.differentiation` | straight-through primitives, smooth maximum, exact adjoint of the projected damage solve |
| `crax.filters` | cone and disk filters, Heaviside projection, support-rule binarization, block replication |
| `crax.disorder` | periodic and open K-L lognormal fields, reference-grid certification realizations |
| `crax.objectives` | response metrics, CVaR, regularizers, batch losses |
| `crax.optimizer` | MMA step, gated continuation, optimization loop |
| `crax.evaluation` | `simulate`, `simulate_density`, `certify`, stiffness |
| `crax.specimens` | boundary conditions, design masks, specimen builders, compact tension |
| `crax.grid_solver` | stencil multigrid CG for the large compact-tension specimens |
| `crax.statistics` | paired and unpaired comparisons, Holm, direction dependence |
| `crax.designs`, `crax.config` | design files; configuration dataclasses and file readers |

A solver for one discretization: `solver = crax.make_solver(problem, loading)`; `solver.forward_sample(x, strength,
toughness, beta, eta)` (periodic cells also take `macro_voigt`) returns every history; `solver.forward_from_density(rho,
strength, toughness)` the certification solve; `solver.pre_damage_stiffness(x, beta, eta)`. Their methods are jitted
with the solver instance as a static argument: build one solver per discretization and reuse it.

## Numerical provenance

The package is the solver of the paper, split into modules without changing its arithmetic. The regression tests in
`tests/core/` compare forward solves (straight-through and exact-adjoint forward, fixed and rotated directions),
design gradients, optimizer iterations (random directions, local-volume bound, worst-case stiffness, interval
continuation, a finite fracture twin with stiffness floor and connectivity), the certification protocol (square and
rectangular cells, rotated directions), SENT blocks, supercells, standard problems and compact tension with the
original code; on the same machine and JAX version the outputs are bitwise identical. Removed: optimization options
no paper design used (Weibull fields, robust/eroded projection, other optimizers and volume constraints, alternative
damage solvers, soft-forward primitives, geometric-multigrid preconditioning of the general solver, damage penalties,
specific-work and onset objectives, plotting and debugging paths).
