import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import impute_missing_rhythm as impute


def frame(rows):
    return pd.DataFrame(rows, columns=["start_sec", "end_sec", "rhythm"])


def test_imputation_does_not_use_rhythm_after_cutoff(monkeypatch):
    monkeypatch.setattr(impute, "WINDOW", 1000)
    before = frame([(0, 300, "nonAF"), (300, 800, "AF"), (800, 1000, "unknown")])
    one = pd.concat([before, frame([(1000, 1200, "AF")])], ignore_index=True)
    two = pd.concat([before, frame([(1000, 1200, "nonAF")])], ignore_index=True)
    first = impute.completed_features(one, 1000, np.random.default_rng(5))
    second = impute.completed_features(two, 1000, np.random.default_rng(5))
    assert first == pytest.approx(second)


def test_no_unknown_matches_observed_trajectory(monkeypatch):
    monkeypatch.setattr(impute, "WINDOW", 1000)
    record = frame([(0, 300, "nonAF"), (300, 800, "AF"), (800, 1000, "nonAF")])
    burden, density = impute.completed_features(record, 1000, np.random.default_rng(3))
    assert burden == pytest.approx(0.5)
    assert density == pytest.approx(impute.baseline.exact_density([(300, 800)], 1000))


def test_conditional_bridge_uses_only_legal_states():
    widths, states = impute.bridge_path(25, 0, 1, [1 / 100, 1 / 200], np.random.default_rng(42))
    assert sum(widths) == pytest.approx(25)
    assert len(states) == 3
    assert set(states) <= {0, 1}


def test_transition_rate_draws_reflect_gamma_posterior():
    rows = [(0, 100, "nonAF"), (100, 200, "AF")]
    mean = impute.transition_rates(rows)
    rng = np.random.default_rng(0)
    draws = np.array([impute.transition_rates(rows, rng) for _ in range(4000)])
    np.testing.assert_allclose(draws.mean(axis=0), mean, rtol=0.05)
    assert (draws.std(axis=0) > 0).all()


def test_rate_uncertainty_remains_causal_at_cutoff(monkeypatch):
    monkeypatch.setattr(impute, "WINDOW", 1000)
    before = frame([(0, 300, "nonAF"), (300, 800, "AF"), (800, 1000, "unknown")])
    one = pd.concat([before, frame([(1000, 1200, "AF")])], ignore_index=True)
    two = pd.concat([before, frame([(1000, 1200, "nonAF")])], ignore_index=True)
    a = impute.completed_features(one, 1000, np.random.default_rng(8), sample_rates=True)
    b = impute.completed_features(two, 1000, np.random.default_rng(8), sample_rates=True)
    assert a == pytest.approx(b)
