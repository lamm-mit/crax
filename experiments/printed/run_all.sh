#!/usr/bin/env bash
# Steps 2-12 of the printed-specimen pipeline, one process at a time (about 30 min on one CPU core; step 9 takes 28).
# Step 1 (build-plate meshes) and step 4 (re-tracking the Zenodo videos) are run separately; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python}
for s in 02_gauge_solid_fraction 03_crosshead_metrics 05_video_correction 06_gauge_strain_curves 07_statistics \
         08_direction_ratios 09_direction_dependence 10_sensitivity_tracked_only 11_model_predictions \
         12_matched_four_directions; do
    echo "== $s"
    "$PY" "$s.py"
done
