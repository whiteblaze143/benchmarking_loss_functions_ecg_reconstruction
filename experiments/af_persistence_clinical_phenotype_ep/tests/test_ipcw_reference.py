import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_predictive_uncertainty import parent


@pytest.mark.parametrize("estimator", [
    parent.corrected_ipcw_B_numpy,
    parent._m01_a2.corrected_ipcw_A_lifelines,
])
def test_horizon_ties_and_brier_denominators(estimator):
    # Censoring survival drops from 1 to 5/6 at time 1 and to 5/8 at time 2.
    time = np.array([1, 1, 2, 2, 3, 4])
    status = np.array([1, 0, 1, 0, 0, 1])
    known, outcome, weight = estimator(time, status, horizon=2, floor=0)
    np.testing.assert_array_equal(known, [True, False, True, True, True, True])
    np.testing.assert_array_equal(outcome, [1, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(weight, [1, 0, 1.2, 1.2, 1.6, 1.6])
    probability = np.array([0.75, np.nan, 0.75, 0.25, 0.25, 0.25])
    auc, standard, normalized = parent.fast_weighted_auroc_and_briers(outcome, weight, probability)
    assert auc == pytest.approx(1)
    assert standard == pytest.approx((6.6 / 6) / 16)
    assert normalized == pytest.approx(1 / 16)


@pytest.mark.parametrize("floor", [0, 0.01, 0.025, 0.05, 0.10])
def test_censoring_floor(floor):
    time = np.r_[np.ones(199), 3]
    _, _, weight = parent.corrected_ipcw_B_numpy(time, np.zeros(200), horizon=2, floor=floor)
    np.testing.assert_array_equal(weight[:-1], 0)
    assert weight[-1] == pytest.approx(1 / max(floor, 1 / 200))
