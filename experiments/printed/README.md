# Printed specimens: from design cells to the paper's numbers

This folder is the printed-specimen pipeline of the paper (main text "Printed lattices in tension", Fig. 4; SI Section
S18 "Physical tests"; Methods "Printed specimens", "Tensile tests"). It makes the specimen geometry from the design
cells, reduces the tensile load records and the video-extensometer tracks to gauge quantities, and computes every
statistic of the printed tests. Fabrication and test conditions are in [`FABRICATION.md`](FABRICATION.md), slicer settings
in [`print_settings.json`](print_settings.json).

Seven designs were printed as ASTM D638-14 Type I dogbones (gauge and tapers filled with the cell): CRAX-WΩ in 12 load
directions, CRAX-WU along its optimization direction, CRAX-MWΩ in four directions, the squashed honeycomb and the
regular hexagon over their full roses by symmetry, running bond with its bricks along the load, and solid dogbones
printed standing (vertical) and lying flat. 82 specimens were planned and 77 tested.

## Pipeline

Run from this folder, in order (`run_all.sh` runs steps 2-12). Steps 1 and 4 need extra software or data (below);
steps 2, 3 and 5-12 run on one CPU core in about 30 min in total, of which step 9 takes 28 min.

| Step | Script | What it does | Reads | Writes (`results/`) |
|---|---|---|---|---|
| 1 | `01_build_plates.py` | specimen masks (lattice tiling, rotation, islands, tab slots), bottom-up print simulation, meshes, supports, rafts and engraved IDs of the vertical and the flat build plate | `designs/` | `build_plates/{vertical,flat}_plate.stl`, manifests (not versioned) |
| 2 | `02_gauge_solid_fraction.py` | designed gauge solid fraction rho_bar of each design and direction on the as-printed mask | `designs/`, `data/printed/build_plates/` | `gauge_solid_fraction.csv` |
| 3 | `03_crosshead_metrics.py` | peak, toe-corrected displacements, work to peak and to failure, stiffness windows from each load record | `data/printed/tests.csv`, `load_records/` | `crosshead_metrics.csv` |
| 4 | `04_track_gauge.py` | (optional) video gauge strain by template tracking of the deposited videos | Zenodo videos, `data/printed/gauge_tracker_settings.csv` | `gauge_tracks_from_video/` (not versioned) |
| 5 | `05_video_correction.py` | track checks, late-start fill, capture-gap bridge, gauge work / strain / modulus; design-median ratios for tests without a valid track | `data/printed/gauge_tracks/`, step 3 | `tests_corrected.csv`, `video_correction_summary.json` |
| 6 | `06_gauge_strain_curves.py` | every stress-strain curve on the gauge strain | steps 3, 5 | `gauge_strain_curves.npz` |
| 7 | `07_statistics.py` | specific values, test-day model, design means and ratios, direction profiles (ANOVA, swing permutation test, cv), solids, measured vs predicted | steps 2, 5; `data/printed/simulated_dogbones.csv` | `values.csv`, `statistics.json`, `direction_means.csv` |
| 8 | `08_direction_ratios.py` | weakest-direction and single-direction ratios with p values and Holm adjustments | step 7 | `direction_ratios.json` |
| 9 | `09_direction_dependence.py` | size of the direction effect D with intervals, sup-Z contrasts, Holm, calibration, power, upper-bound and leave-one-out checks, model sensitivities | step 7 | `direction_dependence.json` |
| 10 | `10_sensitivity_tracked_only.py` | D, rose-mean and weakest-direction work ratios on the 54 tracked tests alone | steps 5, 7 | `sensitivity_tracked_only.json` |
| 11 | `11_model_predictions.py` | periodic-cell peak and work ratios at l_ch/L = 0.103 (every cell at l = 0.025 L); load step of the finite-dogbone peaks | `data/printed/periodic_cell_predictions.csv`, `simulated_dogbones.csv`, `predictions/simulated_dogbone_curves.npz` | `model_predictions.json` |
| 12 | `12_matched_four_directions.py` | D over the four printed directions of CRAX-MWΩ (phi = 0, 30, 90, 150) for the four lattices with a direction effect, against the full-rose D and the simulated 12-direction D | steps 7, 9, `data/directional/rose_rows.csv` | `matched_four_directions.json` |

Shared code: `common.py` (paths, constants, design names, readers), `specimens.py` (specimen geometry, print
simulation, meshing). `slicer_settings.py` extracts `print_settings.json` from the slicer projects.

## Inputs

* `data/printed/tests.csv`: the 77 tests of record. A test is named `<session>_<test number>_<specimen ID>` (the
  Bluehill sample file is named by its start time; the specimen ID is engraved on the specimen, e.g. `wq150d1` =
  CRAX-WΩ, raster angle L = 150, replicate 1). Columns: design (public key), `raster_angle_deg` (L),
  `load_direction_deg` (phi = (L - 90) mod 180, the paper's load direction), `equivalent_direction_deg` (by symmetry),
  replicate, `test_day` (1 = 8 October 2026, 2 = 9 October 2026), `video` (frames saved), `grip_event` (specimen moved
  in the fixed grip, seen on video: excluded from the median ratios), `reloaded_after_slip` (the two CRAX-WΩ records
  reloaded after an early slip), `specimen_id_corrected` (one record whose typed identifier is not on the build plate
  and was assigned to the plate's untested specimen; dropped in the identity sensitivity of step 9).
* `data/printed/load_records/<test>.csv`: crosshead record of each test (time, crosshead position, force), as
  exported by Bluehill. `data/printed/gauge_tracks/<test>.csv`: the video gauge track of each test with video (57),
  at full precision, as used for the paper. `data/printed/gauge_tracker_settings.csv`: tracker windows for step 4.
* `data/printed/build_plates/`: the as-built manifests of the two plates. `data/printed/simulated_dogbones.csv`,
  `data/printed/periodic_cell_predictions.csv`: simulation results the printed tests are compared with.
* `designs/<key>/`: the printed cells (support-rule binaries; CRAX-MWΩ at the 0.5 level set of its physical density).
* Zenodo deposit (DOI in `data/README.md`): the 57 processed video-extensometer videos, their frame times and
  calibration images, needed only for step 4 (`python scripts/download_data.py`).

## Outputs and the paper

| Paper item | Output | Field / column |
|---|---|---|
| SI Table "Printed specimens and test parameters" | `FABRICATION.md`, `print_settings.json`, step 1 | |
| SI Table "Printed specimens, planned and tested" (rho_bar, n) | `gauge_solid_fraction.csv`, `data/printed/tests.csv` | `phi_gauge50` |
| SI Table "Video-to-crosshead ratios of the valid tracks" | `video_correction_summary.json` | `design_median_ratios` (modulus column = `rE` x A0 / 115 mm), `n_valid_tracks`, `rejected`; per-test ratios in `tests_corrected.csv` |
| SI Section S18.3 (late start, capture gaps, grip events) | `tests_corrected.csv` | `eps0`, `bridge_*`, `note` |
| SI Section S18.3 "Sensitivity to the imputed tests" | `sensitivity_tracked_only.json` | |
| SI Table "Design means", main Fig. 4b,c | `statistics.json` | `primary.design.{spec_sigma,spec_W,sigma_MPa}` |
| SI Table "Ratios between printed designs" | `statistics.json`, `direction_ratios.json` | `primary.crax_womega_rose_over`, `primary.regular_hexagon_rose_over_squashed_honeycomb`, `primary.single_direction_over_crax_wu`; `weakest_directions`, `single_direction_over_crax_wu` |
| SI Table "Direction means", Fig. "CRAX-WΩ by load direction" | `statistics.json`, `direction_means.csv` | `primary.profiles.<metric>.<design>.{raw,day_adjusted}` |
| SI Table "Direction dependence of the printed designs" | `statistics.json` | `profiles`: `cv_corrected`, `swing_max_over_min`, `swing_null_median`, `swing_perm_p`, `p_F`; `direction_given_day` |
| SI Table "Size of the direction effect" (printed rows), main Fig. 4g | `direction_dependence.json` | `primary_summary`, `multiplicity.supZ.holm_over_6`, `crax_womega_ub95_under_true_isotropy`, `detectability_strength_work`, `analyses.spec_k.*` (stiffness range across models) |
| SI Table "Direction dependence over the four printed directions of CRAX-MWΩ" (Section S18.5 "Four printed directions") | `matched_four_directions.json` | `printed.<quantity>.<design>.{four_directions,full_rose}`, `simulated_l_ch_1p64` |
| SI Fig. "Test-day effect" | `statistics.json` | `test_day` |
| SI Table "Solid dogbones" | `statistics.json`, `tests_corrected.csv` | `primary.vertical_vs_flat` |
| SI Fig. "Every tensile test" | `gauge_strain_curves.npz` | one array per test |
| SI Table "Measured and predicted values", Fig. "Measured against predicted response" | `statistics.json` | `primary.measured_vs_predicted` |
| SI Section S18.5 "Periodic-cell predictions", "Finite-dogbone predictions" (peak step) | `model_predictions.json` | |

The figure scripts are in `paper/figures/` and read these outputs.

## Reproducibility check

Re-running steps 2, 3 and 5-11 on the inputs above reproduces the original analysis: the corrected per-test table, the
gauge-strain curves and the gauge solid fractions are identical; every number of `statistics.json` (4405 values) and
`direction_dependence.json` (6931 values, Monte Carlo included) is identical, and `direction_ratios.json`,
`sensitivity_tracked_only.json` agree with the original to the sixth decimal. `model_predictions.json` gives the paper's
periodic-cell ratios from the matched-length rows (running bond 1.12 [1.08, 1.16], squashed honeycomb 0.76 [0.71, 0.81];
the first rows of these two cells had used l = 0.0125 L and are not shipped), and the finite-dogbone peak steps as before. Step 1 rebuilds the manifests of both plates (positions, plate ends, removed
stubs, specimen and support volumes). Step 4 re-tracks the deposited videos closely (a lattice test: strain at the peak
identical to 4 decimals; a vertical solid, tracked with the solid tracker on the processed video: 1.5 % in strain at
the peak and 2.5 % in modulus).

## Notes

* Directions are keyed by the raster angle L throughout the code, as in the original analysis, so that orderings and
  random streams are unchanged; phi = (L - 90) mod 180 is given next to L in every output.
* The ID text is drawn with Pillow's default font, which also sizes the tab slots (outside the gauge); the specimens
  were made with Pillow 12. `phi_gauge50` does not depend on it.
* The test-day term absorbs the load-cell change between the days (5 kN biaxial cell on day 1, 10 kN axial on day 2).
