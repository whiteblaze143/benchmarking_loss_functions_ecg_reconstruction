#!/usr/bin/env bash
set -euo pipefail

PY="/home/mithunmanivannan/.venv/bin/python3 -u"
SDIR="experiments/af_termination_four_cohort_audit_v2/scripts"
LDIR="experiments/af_termination_four_cohort_audit_v2/logs"

echo "=== START 02 COX HARMONIZATION $(date) ==="
$PY "$SDIR/02_cox_harmonization_and_diagnostics.py" > "$LDIR/step02_cox.log" 2>&1

echo "=== START 03 TEMPORAL LEAKAGE & ANNOTATION $(date) ==="
$PY "$SDIR/03_temporal_leakage_and_annotation_audit.py" > "$LDIR/step03_leak_ann.log" 2>&1

echo "=== START 01c LEVEL C 1000-REP BOOTSTRAP $(date) ==="
$PY "$SDIR/01c_levelC_refit_bootstrap_1000.py" > "$LDIR/step01c_levelC.log" 2>&1

echo "=== START 04 SCIENTIFIC EXTENSIONS $(date) ==="
$PY "$SDIR/04_scientific_extensions.py" > "$LDIR/step04_ext.log" 2>&1

echo "=== ALL AUDIT V2 RUNS COMPLETE $(date) ==="
