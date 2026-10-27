#!/usr/bin/env bash
# Run every reproduction script, one process at a time.
#
#   bash reproduce/run_all.sh --quick     # CPU smoke test of the whole pipeline (tiny grids, about 5 min)
#   bash reproduce/run_all.sh             # the paper's evaluations and analyses (GPU; see README.md for the cost)
#   bash reproduce/run_all.sh --analysis  # only the analysis steps, on the paper's rows in data/ (CPU, minutes)
#
# The optimizations (reproduce/optimize.py, 30-35 GPU-hours each) are not run by this script; see README.md.
# Set PYTHON to choose the interpreter (default: python). Outputs: reproduce/results/ (not versioned).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MODE=${1:-full}
Q=""
[[ "$MODE" == "--quick" ]] && Q="--quick"

run() { echo "=== $*"; "$PYTHON" "$@"; }

if [[ "$MODE" != "--analysis" ]]; then
  if [[ -n "$Q" ]]; then
    run reproduce/optimize.py --design crax_womega $Q
    run reproduce/optimize.py --design simp_komega $Q
    run reproduce/optimize.py --design standard_problems/vnotch_bending/warm_peak $Q
  fi
  run reproduce/certify.py $Q
  run reproduce/certify.py --unbinarized $Q
  run reproduce/roses.py $Q
  run reproduce/roses.py --regime printed $Q
  run reproduce/roses.py --stiffness $Q
  run reproduce/sent.py $Q
  run reproduce/compact_tension.py $Q
  run reproduce/compact_tension.py --regime printed $Q
  run reproduce/crack_paths.py --fields reproduce/results/compact_tension${Q:+_quick}/fields $Q
  run reproduce/supercells.py $Q
  if [[ -n "$Q" ]]; then
    run reproduce/supercells.py --tilings 2x2 --angles 0 90 $Q
  else
    run reproduce/supercells.py --tilings 4x4 8x8 --angles 0 15 30 45 60 75 90 105 120 135 150 165 \
      --designs crax_womega crax_wu running_bond squashed_honeycomb regular_hexagon
  fi
  run reproduce/knockouts.py $Q
  run reproduce/standard_problems.py $Q
  run reproduce/gradient_check.py $Q
  run reproduce/gradient_check.py --no-polish $Q
  run reproduce/batch_sensitivity.py $Q
  run reproduce/discretization_ladder.py $Q
  run reproduce/discretization_ladder.py --panel advantage $Q
  run reproduce/inverse_identification.py --level 1 $Q
  run reproduce/inverse_identification.py --level 2 --design solid $Q
  run reproduce/inverse_identification.py --level 2 --design crax_womega $Q
  run reproduce/inverse_identification.py --level 3 $Q
  run reproduce/inverse_identification.py --level 3 --without-supercell $Q
fi

# analysis: on the new rows after a full run, on the paper's rows in data/ otherwise
R=reproduce/results
if [[ "$MODE" == "full" ]]; then
  run reproduce/analyze_certification.py --rows $R/certification/rows.csv
  run reproduce/analyze_certification.py --unbinarized --rows $R/certification/unbinarized_rows.csv
  run reproduce/analyze_roses.py --rows $R/roses/rose_rows.csv --stiffness $R/roses/stiffness.json
  run reproduce/analyze_roses.py --regime printed --rows $R/roses/rose_rows_printed_regime.csv
  run reproduce/analyze_sent.py --rows $R/sent/sent_rows.csv
  run reproduce/analyze_compact_tension.py --rows $R/compact_tension/compact_tension_rows.csv
  run reproduce/analyze_supercells.py --rows $R/supercells/supercell_rows.csv
  run reproduce/analyze_knockouts.py --rows $R/knockouts/knockout_rows.csv
  run reproduce/analyze_standard_problems.py --rows $R/standard_problems/twin_rows.csv
  run reproduce/analyze_discretization_ladder.py --rows $R/discretization_ladder/factorial_rows.csv \
    --advantage-rows $R/discretization_ladder/advantage_rows.csv
else
  run reproduce/analyze_certification.py $Q
  run reproduce/analyze_certification.py --unbinarized $Q
  run reproduce/analyze_roses.py $Q
  run reproduce/analyze_roses.py --regime printed $Q
  run reproduce/analyze_sent.py $Q
  run reproduce/analyze_compact_tension.py $Q
  run reproduce/crack_paths.py $Q
  run reproduce/analyze_supercells.py $Q
  run reproduce/analyze_knockouts.py $Q
  run reproduce/analyze_standard_problems.py $Q
  run reproduce/analyze_discretization_ladder.py $Q
fi
echo "done: outputs in reproduce/results/"
