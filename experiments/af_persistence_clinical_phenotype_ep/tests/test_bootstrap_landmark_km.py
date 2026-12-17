import sys
from pathlib import Path

import numpy as np
import pytest
from lifelines import KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap_landmark_km import termination_probability


def test_tied_censoring_and_horizon_event_use_correct_risk_sets():
    time = np.array([0.5, 0.5, 1.0, 2.0])
    event = np.array([1, 0, 1, 0])
    assert termination_probability(time, event) == pytest.approx(0.625)
    assert termination_probability(time, event, horizon=0.5) == pytest.approx(0.25)


def test_no_events_and_input_order_invariance():
    time = np.array([2.0, 0.3, 0.5])
    event = np.array([0, 0, 0])
    assert termination_probability(time, event) == 0
    event = np.array([1, 1, 0])
    expected = 1 - KaplanMeierFitter().fit(time, event).predict(1.0)
    assert termination_probability(time[::-1], event[::-1]) == pytest.approx(expected)
