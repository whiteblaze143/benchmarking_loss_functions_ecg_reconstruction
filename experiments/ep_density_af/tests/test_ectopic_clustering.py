import importlib.util
import itertools
from pathlib import Path
import numpy as np
import pytest

p = Path(__file__).resolve().parents[1] / 'scripts/ectopic_clustering.py'
s = importlib.util.spec_from_file_location('ectopic_clustering', p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def test_undefined_and_degenerate():
    for k in (0, 1):
        assert m.clustering([i < k for i in range(8)], [1]*8, [0]*8) is None
    assert m.clustering([1]*8, [1]*8, [0]*8)['degenerate']


def test_pair_and_reversal():
    a = [1, 1, 0, 0, 0, 0, 0, 0]
    b = [1, 0, 0, 0, 0, 0, 0, 1]
    assert m.clustering(a, [1]*8, [0]*8, 2)['q'] == 1
    assert m.clustering(b, [1]*8, [0]*8, 2)['q'] == 0
    assert m.clustering(a, [1]*8, [0]*8, 2)['excess'] == m.clustering(a[::-1], [1]*8, [0]*8, 2)['excess']


def test_exhaustive_expectation_with_gap_and_exclusions():
    valid = np.array([1, 1, 0, 1, 1, 1, 1], bool)
    blocks = [0, 0, 0, 1, 1, 1, 1]
    vertices = np.flatnonzero(valid)
    q = []
    for ids in itertools.combinations(vertices, 3):
        x = np.zeros(len(valid), bool); x[list(ids)] = True
        r = m.clustering(x, valid, blocks, 2); q.append(r['q'])
    assert np.mean(q) == pytest.approx(r['expected'])
    assert r['edges'] == 6


def test_no_implicit_compression_or_block_reuse():
    result = m.clustering([1, 0, 1], [1, 0, 1], [0, 0, 0], 1)
    assert result['q'] == 0
    with pytest.raises(ValueError):
        m.clustering([1, 0, 1], [1, 0, 1], [0, 1, 0], 2)


def test_independent_count_preserving_permutation():
    rng = np.random.default_rng(20261212)
    n, k, lag = 25, 5, 3
    x = np.r_[np.ones(k, dtype=bool), np.zeros(n-k, dtype=bool)]
    samples = []
    for _ in range(10000):
        perm = rng.permutation(x)
        positions = np.flatnonzero(perm)
        pairs = sum(0 < b-a <= lag for i, a in enumerate(positions) for b in positions[i+1:])
        samples.append(pairs / (k*(k-1)/2))
    reference = m.clustering(x, np.ones(n, bool), np.zeros(n, int), lag)['expected']
    assert np.mean(samples) == pytest.approx(reference, abs=.004)


def test_all_attainable_short_sequence_values():
    values = []
    for positions in itertools.combinations(range(7), 3):
        x = np.zeros(7, bool); x[list(positions)] = True
        values.append(m.clustering(x, [1]*7, [0]*7, 1)['q'])
    assert min(values) == 0
    assert max(values) == pytest.approx(2/3)


def test_excluded_rhythm_blocks_never_join():
    # Two ectopic beats are close by position but separated by an excluded rhythm.
    result = m.clustering([1, 0, 1], [1, 0, 1], [0, 1, 2], 5)
    assert result['q'] == 0
    assert result['expected'] == 0


def test_nontarget_ventricular_beat_keeps_its_position():
    # Target beats surround a classified non-target beat; they are two positions apart.
    result = m.clustering([1, 0, 1], [1, 1, 1], [0, 0, 0], 1)
    assert result['q'] == 0


def test_beat_lag_does_not_measure_elapsed_time():
    # The same beat sequence can span different elapsed times at different sinus rates.
    beats = [1, 0, 1, 0, 0]
    slow_times = np.array([0., 1., 2., 3., 4.])
    fast_times = slow_times / 2
    first = m.clustering(beats, [1]*5, [0]*5, 2)
    assert first == m.clustering(beats, [1]*5, [0]*5, 2)
    assert slow_times[2] - slow_times[0] != fast_times[2] - fast_times[0]


def test_global_null_is_not_block_conditioned_null():
    # One event per two-beat block: a block-conditioned permutation cannot form a pair.
    result = m.clustering([1, 0, 1, 0], [1]*4, [0, 0, 1, 1], 1)
    assert result['q'] == 0
    assert result['expected'] == pytest.approx(1/3)
    assert result['excess'] == pytest.approx(-1/3)
    assert m.block_conditioned_expectation([1, 0, 1, 0], [1]*4, [0, 0, 1, 1], 1) == 0


def test_block_conditioned_expectation_matches_exhaustive_placements():
    blocks = [0]*4 + [1]*5
    observed = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0], bool)
    values = []
    for left in itertools.combinations(range(4), 2):
        for right in itertools.combinations(range(4, 9), 1):
            x = np.zeros(9, bool); x[list(left + right)] = True
            values.append(m.clustering(x, [1]*9, blocks, 2)['q'])
    assert m.block_conditioned_expectation(observed, [1]*9, blocks, 2) == pytest.approx(np.mean(values))


def test_analytic_variance_matches_exhaustive_distribution():
    p = Path(__file__).resolve().parents[1] / 'scripts/analytic_null.py'
    spec = importlib.util.spec_from_file_location('analytic', p)
    analytic = importlib.util.module_from_spec(spec); spec.loader.exec_module(analytic)
    n, k, lag = 8, 3, 2
    values = []
    for positions in itertools.combinations(range(n), k):
        x = np.zeros(n, bool); x[list(positions)] = True
        values.append(m.clustering(x, [1]*n, [0]*n, lag)['q'])
    mean, variance = analytic.moments(n, k, lag)
    assert mean == pytest.approx(np.mean(values))
    assert variance == pytest.approx(np.var(values))


def test_analytic_moments_across_small_finite_populations():
    p = Path(__file__).resolve().parents[1] / 'scripts/analytic_null.py'
    spec = importlib.util.spec_from_file_location('analytic_grid', p)
    analytic = importlib.util.module_from_spec(spec); spec.loader.exec_module(analytic)
    for n in range(3, 10):
        for k in range(2, n + 1):
            for lag in range(1, n):
                values = []
                for positions in itertools.combinations(range(n), k):
                    # Independent direct pair counting rather than the production graph routine.
                    hits = sum(b-a <= lag for i, a in enumerate(positions) for b in positions[i+1:])
                    values.append(hits / (k*(k-1)/2))
                mean, variance = analytic.moments(n, k, lag)
                assert mean == pytest.approx(np.mean(values), abs=1e-12)
                assert variance == pytest.approx(np.var(values), abs=1e-12)


def test_feasibility_contract_keeps_outcome_and_exposure_separate():
    p = Path(__file__).resolve().parents[1] / 'scripts/feasibility_table_contract.py'
    spec = importlib.util.spec_from_file_location('contract', p)
    contract = importlib.util.module_from_spec(spec); spec.loader.exec_module(contract)
    ex = {'patient_key', 'episode_key', 'density', 'burden'}
    ph = {'patient_key', 'episode_key', 'ectopic_count', 'clustering'}
    assert contract.validate_schemas(ex, ph)
    with pytest.raises(ValueError, match='mixed-domain'):
        contract.validate_schemas(ex | {'clustering'}, ph)
    with pytest.raises(ValueError, match='mixed-domain'):
        contract.validate_schemas(ex, ph | {'density'})


def test_missing_observation_requires_explicit_break_not_compression():
    # True order has an unobserved beat between the two target events.
    complete = m.clustering([1, 0, 1], [1, 1, 1], [0, 0, 0], 1)
    assert complete['q'] == 0
    # Naively deleting the unknown beat invents adjacency: this is intentionally wrong.
    compressed = m.clustering([1, 1], [1, 1], [0, 0], 1)
    assert compressed['q'] == 1
    # When an interval is known to be missing, distinct blocks prevent the false pair.
    interrupted = m.clustering([1, 1], [1, 1], [0, 1], 1)
    assert interrupted['q'] == 0
    assert interrupted['expected'] == 0


def test_invalid_block_reuse_rejected_even_for_undefined_statistic():
    for x in ([0, 0, 0], [1, 0, 0]):
        with pytest.raises(ValueError, match='contiguous'):
            m.clustering(x, [1, 1, 1], [0, 1, 0], 1)


@pytest.mark.parametrize('ectopic,eligible,blocks,lag', [
    ([1, np.nan, 0], [1, 1, 1], [0, 0, 0], 1),
    ([1, 0, 0], [1, np.nan, 1], [0, 0, 0], 1),
    ([1, 2, 0], [1, 1, 1], [0, 0, 0], 1),
    ([1, 0, 0], [1, 1, 1], [0, np.nan, 0], 1),
    ([1, 0, 0], [1, 1, 1], [0, 0, 0], 1.5),
    ([1, 0, 0], [1, 1, 1], [0, 0, 0], True),
])
def test_missing_or_invalid_inputs_fail_instead_of_becoming_beats(ectopic, eligible, blocks, lag):
    with pytest.raises(ValueError):
        m.clustering(ectopic, eligible, blocks, lag)
