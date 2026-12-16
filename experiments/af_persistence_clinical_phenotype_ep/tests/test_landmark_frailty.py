import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gamma

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from landmark_frailty import termination_probabilities, weibull_log_likelihood


def test_shared_frailty_integrates_before_conditioning_on_entry():
    time = np.array([0.8, 1.4, 2.0])
    entry = np.array([0.2, 0.6, 0.3])
    event = np.array([1, 0, 1])
    patient = np.array([0, 0, 1])
    shape, scale, theta = 1.4, 0.9, 0.7
    prior = gamma(a=1 / theta, scale=theta)
    expected = 0.0
    for p in range(2):
        keep = patient == p
        h_exit = (time[keep] / scale) ** shape
        h_entry = (entry[keep] / scale) ** shape
        hazard = (shape / scale) * (time[keep] / scale) ** (shape - 1)
        numerator, _ = quad(lambda z: prior.pdf(z) * np.prod(
            (z * hazard) ** event[keep] * np.exp(-z * h_exit)), 0, np.inf)
        denominator, _ = quad(lambda z: prior.pdf(z) * np.exp(-z * h_entry.sum()), 0, np.inf)
        expected += np.log(numerator / denominator)
    result = weibull_log_likelihood(shape, scale, theta, time, event, entry, patient)
    assert result == pytest.approx(expected, abs=1e-9)


def test_no_frailty_matches_exponential_left_truncated_reference():
    time = np.array([0.8, 1.4, 2.0])
    entry = np.array([0.2, 0.6, 0.3])
    event = np.array([1, 0, 1])
    patient = np.array([0, 0, 1])
    expected = -event.sum() * np.log(0.9) - (time - entry).sum() / 0.9
    assert weibull_log_likelihood(1, 0.9, 0, time, event, entry, patient) == pytest.approx(expected)
    assert weibull_log_likelihood(1, 0.9, 1e-7, time, event, entry, patient) == pytest.approx(expected)


def test_cluster_selection_reduces_frailty_and_termination_probability():
    conditional, single, cluster = termination_probabilities(
        1, 0.9, 0.6, np.array([0.2, 0.2, 0.2]), 1.0, np.array([0, 0, 1]))
    assert (conditional > single).all()
    assert (single[:2] > cluster[:2]).all()
    assert single[2] == pytest.approx(cluster[2])


def test_joint_count_likelihood_includes_zero_opportunity_patients():
    exit_time, event, entry, patient = np.array([0.7]), np.array([1]), np.array([0.0]), np.array([0])
    rate, theta = 5.0, 0.6
    without = weibull_log_likelihood(1, 0.9, theta, exit_time, event, entry, patient, (np.array([1]), rate))
    with_zero = weibull_log_likelihood(1, 0.9, theta, exit_time, event, entry, patient, (np.array([1, 0]), rate))
    assert with_zero - without == pytest.approx(-np.log1p(theta * rate) / theta)


def test_selected_entry_fit_includes_zero_frailty_boundary():
    from landmark_frailty import fit_weibull

    time = np.array([0.4, 0.7, 0.8, 1.4, 2.0, 2.2])
    entry = np.full(len(time), 0.2)
    event = np.array([1, 1, 0, 1, 0, 1])
    patient = np.array([0, 0, 1, 1, 2, 2])
    cls = fit_weibull(time, event, entry, patient)
    independent = fit_weibull(time, event, entry, patient, mode="no_frailty")
    assert cls["log_likelihood"] >= independent["log_likelihood"]


def test_exponential_comparator_matches_event_per_time_at_risk():
    from independent_landmark_survival import fit_independent

    time, entry = np.array([1.0, 2.0]), np.array([0.5, 0.5])
    ll, parameters, probability, converged = fit_independent(time, np.array([1, 0]), entry, "exponential")
    assert (ll, probability) == pytest.approx((np.log(0.5) - 1, 1 - np.exp(-0.5)))
    assert parameters == 1 and converged
