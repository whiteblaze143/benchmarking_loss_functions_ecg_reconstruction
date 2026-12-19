import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from leave_patient_pair_out import cross_patient_auc


def test_only_cross_patient_pairs_contribute_with_ties_and_weights():
    outcome = np.array([1, 0, 1, 0])
    patient = np.array(["a", "a", "b", "b"])
    prediction = np.array([0.6, 0.1, 0.4, 0.6])
    weight = np.array([2, 1, 1, 3])
    score, total, count = cross_patient_auc(outcome, weight, prediction, patient)
    # Case a vs control b ties, case b vs control a is concordant.
    assert score == pytest.approx((6 * 0.5 + 1) / 7)
    assert total == 7
    assert count == 2


def test_no_cross_patient_case_control_comparison_is_undefined():
    score, weight, count = cross_patient_auc(
        np.array([1, 0, 0]), np.array([1, 1, 0]), np.array([0.8, 0.2, 0.3]),
        np.array(["a", "a", "b"]))
    assert np.isnan(score)
    assert weight == count == 0
