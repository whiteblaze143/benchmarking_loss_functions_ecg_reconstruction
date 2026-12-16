#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="/home/mithunmanivannan/.venv/bin/python3 -u"
SDIR="experiments/spitaler_aligned_af_entrenchment/scripts"
LDIR="experiments/spitaler_aligned_af_entrenchment/logs"

echo "=== START 03 PHYSIOLOGICAL HIERARCHY & INTERACTION $(date) ==="
$PY "$SDIR/03_physiological_hierarchy_and_interaction.py" > "$LDIR/step03.log" 2>&1

echo "=== START 04 RECENCY EXPOSURE & DYNAMIC $(date) ==="
$PY "$SDIR/04_recency_exposure_and_dynamic_models.py" > "$LDIR/step04.log" 2>&1

echo "=== START 05 REPORTS & FIGURES $(date) ==="
$PY "$SDIR/05_generate_spitaler_reports_and_figures.py" > "$LDIR/step05.log" 2>&1

echo "=== ALL SPITALER STEPS COMPLETE $(date) ==="
