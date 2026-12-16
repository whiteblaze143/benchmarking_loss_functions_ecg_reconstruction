#!/usr/bin/env bash
set -euo pipefail

PY_MAIN="/home/mithunmanivannan/.venv/bin/python3 -u"
PY_PFN="/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python -u"
SDIR="experiments/af_termination_four_cohort_extension/scripts"
LDIR="experiments/af_termination_four_cohort_extension/logs"

echo "=== START STAGE III-IV $(date) ==="
$PY_MAIN "$SDIR/05_stage3_4_permutations_loco_cv.py" > "$LDIR/stage3_4_perm.log" 2>&1
$PY_PFN  "$SDIR/05b_survivalpfn_permutations.py" > "$LDIR/stage3_4_pfn.log" 2>&1

echo "=== START STAGE V $(date) ==="
$PY_MAIN "$SDIR/06_stage5_feature_ablations.py" > "$LDIR/stage5_abl.log" 2>&1
$PY_PFN  "$SDIR/06b_survivalpfn_targeted_ablations.py" > "$LDIR/stage5_pfn.log" 2>&1

echo "=== START STAGE VI-X $(date) ==="
$PY_MAIN "$SDIR/07_stage6_10_temporal_and_robustness.py" > "$LDIR/stage6_10_temp_rob.log" 2>&1

echo "=== ALL STAGES 3-10 COMPLETE $(date) ==="
