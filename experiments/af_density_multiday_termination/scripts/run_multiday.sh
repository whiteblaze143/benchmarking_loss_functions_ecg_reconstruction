#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="/home/mithunmanivannan/.venv/bin/python3 -u"
SDIR="experiments/af_density_multiday_termination/scripts"
LDIR="experiments/af_density_multiday_termination/logs"

echo "=== START 01 ELIGIBILITY & FEATURES $(date) ==="
$PY "$SDIR/01_multiday_eligibility_and_features.py" > "$LDIR/step01.log" 2>&1

echo "=== START 02 MATCHED COX & FIXED BASELINE $(date) ==="
$PY "$SDIR/02_matched_window_associations_and_baseline.py" > "$LDIR/step02.log" 2>&1

echo "=== START 03 MULTISCALE PRED, SEGMENTATION, INFLUENCE & DYNAMIC $(date) ==="
$PY "$SDIR/03_multiscale_prediction_and_robustness.py" > "$LDIR/step03.log" 2>&1

echo "=== START 04 REPORTS & FIGURES $(date) ==="
$PY "$SDIR/04_generate_multiday_reports_and_figures.py" > "$LDIR/step04.log" 2>&1

echo "=== ALL MULTIDAY STEPS COMPLETE $(date) ==="
