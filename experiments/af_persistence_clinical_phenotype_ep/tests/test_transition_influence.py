import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_transition_influence import estimate, summarize


def test_patient_resampling_keeps_complete_clusters_and_records_failures():
    data = pd.DataFrame({
        "patient_id": ["a", "a", "b", "c", "d", "e"],
        "density": [0.1, 0.1, 0.2, 0.3, 0.4, 0.6],
        "burden": [0.5, 0.5, 0.6, 0.4, 0.2, 0.3],
        "exposure_hours": [1, 2, 2, 1, 3, 1],
        "transitions": [1, 1, 2, 3, 1, 4],
    })
    result = summarize(data, repetitions=30)
    assert result["patients"] == 5
    assert result["bootstrap_valid"] + result["bootstrap_invalid"] == 30
    assert result["leave_out_valid"] + result["leave_out_invalid"] == 5
    assert result["max_patient_event_share"] == pytest.approx(4 / 12)
    assert np.isfinite(result["log_rate_ratio"])


def test_rank_deficient_predictors_are_not_treated_as_a_fit():
    data = pd.DataFrame({"density": [0.1, 0.2, 0.3], "burden": [0.2, 0.4, 0.6],
                         "exposure_hours": [1, 1, 1], "transitions": [1, 2, 3]})
    assert np.isnan(estimate(data))
