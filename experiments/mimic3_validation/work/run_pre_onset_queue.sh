#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
echo "Starting CPU pre-onset replay as revised predictions become available"
exec nice -n 5 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 \
    "$HOME/.venv/bin/python" -u experiments/mimic3_validation/14_pilot_pre_onset.py
