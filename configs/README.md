# Configs

Run recipes of every paper design and the evaluation protocols, as JSON. Every config states the phase-field length
explicitly (`phase_field_length`, in cell widths L; 0.025 for every periodic design and protocol): it is a physical
property of the problem, never derived from the mesh.

## optimization/

One file per design in `designs/` (`<key>.json`) and `standard_problems/<problem>/<variant>.json` for the twins.
Each records the problem, material, phase field, interpolation and floors, loading window, steps x sweeps, direction
of loading, disorder statistics, objective and risk measure, batch size, optimization and monitor seeds, constraints
(volume, local volume), filter and projection with the beta schedule, optimizer (MMA, move limit 0.012), start,
differentiation mode, and the outcome of the run (iterations, final beta, grey fraction). Values come from each
run's recorded settings and the run log, cross-checked against SI Tables S1-S2.

## evaluation/

| Protocol | Used for |
|---|---|
| `certification.json` | uniaxial certification, resolution 200, 136 x 6, 48 held-out realizations (Fig. 2d,e; SI Tables cert_wu, cert_wulv) |
| `rose.json` | 12-direction roses, 16 realizations per direction (Fig. 3; SI Tables dirprofile, rosecert, roses, voigt); block `printed_regime`: the l_ch/L = 0.103 roses of SI Table direction_D (material, 0.6 % strain window, designs) |
| `unbinarized_certification.json` | certification of unbinarized designs and the CRAX-WU-LV seed table |
| `supercell.json` | 1 x 1 to 16 x 16 supercells, 68 x 6 (Fig. 5d; SI Figs. S6, S11a,b; SI scale transfer) |
| `sent.json` | virtual SENT specimens, 8 x 9 cells, a/W = 0.45, top displacement 0.09 (regular hexagon: 8 x 5 cells, 8.65 high, 0.087) (Fig. 3a,d, Fig. 5e,f; SI Table si_kq) |
| `compact_tension.json` | virtual compact-tension specimens, both brittleness regimes, pin bearing arcs of +-15 degrees (`boundary.arc_deg`) (Fig. 5g; SI Table si_ct, SI Figs. S9-S11) |
| `knockout.json` | single-member knockouts (SI Table defects) |
| `standard_problems.json` | twin evaluations of the eight standard problems; `evaluation_runs`: displacement window and designs of each of the 13 evaluation runs (Fig. 2a,b; SI Table twins) |
| `protocol_ladder.json` | discretization-bias study (SI ladder figure) |
| `printed_regime_dogbone.json` | simulated dogbones at the printed-resin regime (SI printed-test predictions) |

## Machine-readable block (`"crax"`)

Every file of `optimization/` (and `evaluation/certification.json`, `evaluation/rose.json`) ends with a `"crax"` block:
the complete `crax.to_dict()` form of a `crax.Recipe` (respectively `crax.CertificationProtocol`), with every field,
nested `problem` (incl. `material`), `loading` and `disorder`. It was generated from each original run's `summary.json`
with `crax.config.recipe_from_run_summary`, taking the settings the summaries do not record from the run's launch
settings (material, load mode and load cases of the optimization, slope cap of the continuation, local-volume preview
tolerance) and from the descriptive part of the file (optimization seed, start); warm starts point to their initial
design in `designs/`. Load it with

```python
import crax
recipe = crax.load_recipe("configs/optimization/crax_womega.json")        # = crax.from_dict(crax.Recipe, cfg["crax"])
protocol = crax.load_protocol("configs/evaluation/certification.json")
```

Checked without simulation: each block loads back into the dataclasses unchanged; every mapped summary value (up to 56
per run: mesh, phase-field length, filter radius, floors, load program, disorder, objective, batch, constraints,
connectivity penalty, beta schedule and gate, convergence rule) equals the block; and the descriptive fields above it
agree with the block. Two runs cannot be restarted from the block alone: `crax_wu_lv_seed777_rerun` and
`crax_wu_lv_seed888_rerun` resume iteration 1000 of their seed runs (copy that run's `checkpoint.npz`, Zenodo
`optimization_histories`, into the output folder). The other evaluation protocols (supercells, SENT, compact tension,
knockouts, standard problems, ladder, printed-regime dogbones) are read field by field by the scripts in `reproduce/`
(`reproduce/common.py`), which take every protocol value from these files rather than from constants.
