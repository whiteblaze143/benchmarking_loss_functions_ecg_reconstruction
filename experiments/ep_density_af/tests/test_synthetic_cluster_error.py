import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ectopic_clustering import clustering
from synthetic_cluster_error import pair_fraction, simulate


def test_independent_pair_count_agrees_with_graph():
    x = np.zeros(20, dtype=bool)
    x[[1, 2, 6, 15]] = True
    assert pair_fraction(np.flatnonzero(x), 5) == clustering(x, [1]*20, [0]*20, 5)['q']
    assert pair_fraction([1], 5) is None


def test_perturbations_record_undefined_and_fixed_seed():
    a = simulate(30, 2, 5, 50, np.random.default_rng(7))
    assert a['missing_undefined'] == 50
    assert a['missing_p95_abs_change'] == ''
    assert a == simulate(30, 2, 5, 50, np.random.default_rng(7))
    assert 0 <= a['extra_p95_abs_change'] <= 1
