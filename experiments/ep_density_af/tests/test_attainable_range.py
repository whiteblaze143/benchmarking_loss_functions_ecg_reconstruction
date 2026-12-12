"""Compare the range dynamic program with direct exhaustive pair counting."""
import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from attainable_range import bounds


def test_matches_independent_enumeration_with_gaps_and_blocks():
    for n in range(3, 9):
        for eligible in ([True]*n, [i != n//2 for i in range(n)]):
            for blocks in ([0]*n, [0 if i < n//2 else 1 for i in range(n)]):
                vertices = [i for i in range(n) if eligible[i]]
                for k in range(2, len(vertices)+1):
                    for lag in range(1, min(n, 4)):
                        hits = [sum(j-i <= lag and blocks[i] == blocks[j]
                                    for i, j in itertools.combinations(selected, 2))
                                for selected in itertools.combinations(vertices, k)]
                        result = bounds(eligible, blocks, k, lag)
                        assert (result['min_pairs'], result['max_pairs']) == (min(hits), max(hits))
                        assert result['min_q'] == pytest.approx(min(hits)/(k*(k-1)/2))
                        assert result['max_q'] == pytest.approx(max(hits)/(k*(k-1)/2))


def test_bounds_not_always_zero_to_one():
    assert bounds([1]*7, [0]*7, 3, 1)['max_q'] == pytest.approx(2/3)
    assert bounds([1]*5, [0]*5, 5, 1)['min_q'] == pytest.approx(4/10)
    assert bounds([1]*5, [0]*5, 5, 1)['max_q'] == pytest.approx(4/10)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError): bounds([1, 1], [0, 0], 1)
    with pytest.raises(ValueError): bounds([1, 1, 1], [0, 1, 0], 2)
    with pytest.raises(ValueError): bounds([1, 1], [0], 2)
    with pytest.raises(ValueError): bounds([1, 1], [0, 0], 2, 0)
