import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refit_loco_bootstrap import paired_score, sample_patients


def test_bootstrap_keeps_full_patient_clusters_and_cohort_sizes():
    data = pd.DataFrame({"cohort": ["A", "A", "A", "B", "B", "B", "B"],
                         "patient_id": ["1", "1", "2", "3", "3", "4", "4"],
                         "episode_value": [1, 2, 3, 4, 5, 6, 7]})
    draw = sample_patients(data, np.random.default_rng(3))
    assert draw.groupby("cohort").patient_id.nunique().to_dict() == {"A": 2, "B": 2}
    for _, group in draw.groupby("patient_id"):
        assert group.episode_value.tolist() in ([1, 2], [3], [4, 5], [6, 7])


def test_undefined_heldout_auc_invalidates_draw():
    data = pd.DataFrame({"cohort": ["A", "A", "B", "B"],
                         "patient_id": ["1", "2", "3", "4"],
                         "remaining_sec": [100, 100, 100, 100],
                         "terminated": [1, 1, 1, 1]})
    value, reason = paired_score(data)
    assert np.isnan(value)
    assert reason == "undefined_test_auc"


def test_missing_original_outcomes_fail_loudly():
    with pytest.raises(KeyError):
        paired_score(pd.DataFrame({"cohort": ["A", "B"], "patient_id": ["1", "2"]}))
