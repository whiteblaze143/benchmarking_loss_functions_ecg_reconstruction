"""Synthetic preservation checks for the declared conditional surrogate generator."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).with_name("06_conditional_surrogate.py")
spec = importlib.util.spec_from_file_location("conditional", SCRIPT)
conditional = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conditional)


def check_preservation(spans, lengths, duration):
    observed = np.array([b-a for a,b in spans])
    assert len(spans) == len(lengths)
    assert np.allclose(np.sort(observed), np.sort(lengths), rtol=0, atol=1e-8)
    assert np.isclose(sum(observed), sum(lengths), rtol=0, atol=1e-8)
    assert np.isclose(observed.max(), max(lengths), rtol=0, atol=1e-8)
    assert spans[0][0] >= -1e-8 and spans[-1][1] <= duration + 1e-8
    assert all(spans[i][1] <= spans[i+1][0] + 1e-8 for i in range(len(spans)-1))


def test_primary_preserves_af_episode_architecture():
    lengths = [20.0, 80.0, 40.0, 120.0]
    spans = conditional.constrained_surrogate(lengths, 1000.0, np.random.default_rng(7))
    check_preservation(spans, lengths, 1000.0)


def test_left_edge_constraint_keeps_af_at_window_start():
    lengths = [20.0, 80.0, 40.0, 120.0]
    spans = conditional.constrained_surrogate(lengths, 1000.0,
        np.random.default_rng(8), preserve_left_edge_af=True)
    check_preservation(spans, lengths, 1000.0)
    assert spans[0][0] == 0.0


def test_previous_episode_and_recovery_gap_are_fixed():
    lengths = [20.0, 80.0, 40.0, 120.0]
    anchored_start, duration = 500.0, 1000.0
    spans = conditional.constrained_surrogate(lengths, duration,
        np.random.default_rng(9), anchor_previous=True,
        previous_start=anchored_start, preserve_left_edge_af=True)
    check_preservation(spans, lengths, duration)
    assert any(np.isclose(a, anchored_start) and np.isclose(b-a, lengths[-1]) for a,b in spans)
    assert np.isclose(duration - spans[-1][1], 380.0)
