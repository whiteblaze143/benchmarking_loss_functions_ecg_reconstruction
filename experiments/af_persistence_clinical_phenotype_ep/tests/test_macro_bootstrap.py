import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from macro_bootstrap import paired_macro_bootstrap


def test_equal_cohort_weights_and_intact_patient_clusters():
    cohort = np.array(["a", "a", "b", "b", "b", "b"])
    patient = np.array([1, 2, 1, 1, 2, 2])

    def score(rows, stratum):
        if stratum == 1:
            assert sum(rows == 2) == sum(rows == 3)
            assert sum(rows == 4) == sum(rows == 5)
            return -0.2
        return 0.6

    point, lower, upper, direction, valid = paired_macro_bootstrap(cohort, patient, score, 100)
    assert (point, lower, upper, direction) == pytest.approx((0.2, 0.2, 0.2, 1))
    assert valid == 100


def test_undefined_cohort_invalidates_entire_draw():
    cohort = np.array(["a", "a", "b", "b"])
    patient = np.array([1, 2, 1, 2])

    def score(rows, stratum):
        if stratum == 1 and len(np.unique(rows)) < 2:
            return np.nan
        return 0.4

    point, lower, upper, direction, valid = paired_macro_bootstrap(cohort, patient, score, 100)
    assert point == pytest.approx(0.4)
    assert 0 < valid < 90
    assert np.isnan([lower, upper]).all()
    assert direction == 1
