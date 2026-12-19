import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fixed_baseline_transition_rates import followup_states


def test_cutoff_and_unknown_boundaries():
    record = pd.DataFrame([
        (0, 10, "nonAF"), (10, 20, "AF"), (20, 25, "unknown"),
        (25, 30, "AF"), (30, 40, "nonAF"), (40, 45, "AF"),
    ], columns=["start_sec", "end_sec", "rhythm"])
    result = followup_states(record, 10)
    assert result["AF"]["transitions"] == 1
    assert result["nonAF"]["transitions"] == 1
    assert result["AF"]["exposure_hours"] == 20 / 3600
    assert result["nonAF"]["exposure_hours"] == 10 / 3600


def test_future_perturbation_does_not_change_baseline_features():
    from audit_fixed_baseline import baseline

    early = pd.DataFrame([(0, 2000, "AF"), (2000, 3600, "nonAF")],
                         columns=["start_sec", "end_sec", "rhythm"])
    late = pd.concat([early, pd.DataFrame([(3600, 5000, "AF")], columns=early.columns)])
    for frame in (early, late):
        frame["dur_sec"] = frame.end_sec - frame.start_sec
    a = baseline.clip_window_intervals(early, 0, 3600)
    b = baseline.clip_window_intervals(late, 0, 3600)
    np.testing.assert_equal(a[:3], b[:3])
    assert a[3] == b[3]
