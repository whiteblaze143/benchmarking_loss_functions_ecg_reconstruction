#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
base=experiments/mimic3_validation
py="$HOME/.venv/bin/python"
export TF_FORCE_GPU_ALLOW_GROWTH=true OPENBLAS_NUM_THREADS=1
run() {
    printf '%s starting %s\n' "$(date -Is)" "$1"
    "$py" -u "$base/$1" > "$base/work/$2.log" 2>&1
    printf '%s finished %s\n' "$(date -Is)" "$1"
}
wait_for_session() {
    printf '%s waiting for %s\n' "$(date -Is)" "$1"
    while tmux has-session -t "=$1" 2>/dev/null; do sleep 15; done
}
wait_for_gpu_slot() {
    printf '%s waiting for a free inference slot\n' "$(date -Is)"
    while tmux has-session -t '=holter_val' 2>/dev/null &&
          tmux has-session -t "=${1}" 2>/dev/null; do
        sleep 15
    done
}
verify_predictions() {
    "$py" - "$base" "$1" <<'PY'
from pathlib import Path
import sys
import pandas as pd

base, stage = Path(sys.argv[1]), sys.argv[2]
if stage == "pilot":
    cohort = pd.read_csv(base / "tables/pilot50_selected_cohort.csv")
    directory = base / "predictions_pilot50"
else:
    cohort = pd.read_csv(base / "tables/bashar_45_records_reconciled.csv")
    cohort = cohort[cohort["found"]]
    directory = base / "predictions"
missing = [wf for wf in cohort["wf_filename"].unique() if not (directory / f"{wf}.parquet").is_file()]
if missing:
    raise SystemExit(f"{stage} predictions missing for {len(missing)} masters: {missing}")
print(f"{stage}: verified prediction files for {cohort['wf_filename'].nunique()} masters")
PY
}
case "$1" in
    headers)
        run 09_header_audit_expansion.py 09_hdr
        wait_for_session pilot50_dl
        run 10_select_pilot50.py 10_select
        run 11_download_pilot50.py 11_pilot_dl_revised
        ;;
    validation)
        wait_for_gpu_slot pilot50_original
        # During a pilot handoff, reserve its slot until the revised job owns it.
        if grep -q "Prioritizing revised pilot" "$base/work/queue_pilot.log"; then
            wait_for_gpu_slot mimic3_pilot_queue
        fi
        run 03_run_detectors_45.py 03_infer
        verify_predictions validation
        run 04_evaluate_and_report.py 04_eval
        run 07_corrected_validation_audit.py 07_corrected_eval
        run 06_summary_and_figures.py 06_summary
        ;;
    pilot)
        wait_for_session mimic3_headers
        # The headers/download session can also exit on a failure.
        grep -q 'PILOT-50 DOWNLOAD COMPLETE' "$base/work/11_pilot_dl_revised.log"
        original_pid=$(tmux list-panes -t pilot50_original -F '#{pane_pid}' 2>/dev/null || true)
        if [[ -n "$original_pid" ]] && [[ "$(ps -p "$original_pid" -o args=)" == *"$base/12_pilot50_infer.py"* ]]; then
            printf '%s Prioritizing revised pilot and reusing completed prediction files\n' "$(date -Is)"
            kill -TERM "$original_pid"
            wait_for_session pilot50_original
        fi
        if ! grep -q "Prioritizing revised pilot" "$base/work/queue_pilot.log"; then
            wait_for_gpu_slot mimic3_validation_queue
        fi
        run 12_pilot50_infer.py 12_pilot_infer_final
        verify_predictions pilot
        run 13_pilot50_density_and_e01_e06.py 13_pilot_analysis
        ;;
esac
