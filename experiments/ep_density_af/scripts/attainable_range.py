"""Exact range of the short-lag pair count for a fixed eligible beat graph.

Synthetic/design-stage use only. Runtime grows exponentially with lag.
"""
from math import comb


def bounds(eligible, blocks, k, lag=5):
    """Return min/max numerator and Q over all placements of k target beats.

    Positions remain on the original clock; blocks must be contiguous. The
    dynamic-programming state stores the last `lag` target bits and total k.
    This conditions on total k only, not on block-specific target counts.
    """
    if len(eligible) != len(blocks) or type(lag) is not int or lag < 1:
        raise ValueError('Aligned sequences and a positive integer lag are required')
    if type(k) is not int or not 2 <= k <= sum(bool(v) for v in eligible):
        raise ValueError('Require 2 <= k <= the number of eligible positions')
    seen = set()
    previous = None
    states = {(0, 0): (0, 0)}
    mask_limit = (1 << lag) - 1
    for i, (valid, block) in enumerate(zip(eligible, blocks)):
        if i == 0 or block != previous:
            if block in seen:
                raise ValueError('Block IDs must identify contiguous segments')
            seen.add(block)
            previous = block
            # Histories from different blocks cannot make an edge.
            reset = {}
            for (count, _), (lo, hi) in states.items():
                key = (count, 0)
                old = reset.get(key, (lo, hi))
                reset[key] = (min(old[0], lo), max(old[1], hi))
            states = reset
        new = {}
        for (count, history), (lo, hi) in states.items():
            for choose in (0, 1) if valid and count < k else (0,):
                extra = history.bit_count() if choose else 0
                key = (count + choose, ((history << 1) | choose) & mask_limit)
                old = new.get(key, (lo + extra, hi + extra))
                new[key] = (min(old[0], lo + extra), max(old[1], hi + extra))
        states = new
    finalists = [value for (count, _), value in states.items() if count == k]
    minimum = min(value[0] for value in finalists)
    maximum = max(value[1] for value in finalists)
    denom = comb(k, 2)
    return {'min_pairs': minimum, 'max_pairs': maximum,
            'min_q': minimum / denom, 'max_q': maximum / denom}
