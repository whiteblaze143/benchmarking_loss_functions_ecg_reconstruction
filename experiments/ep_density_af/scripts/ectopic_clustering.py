"""Count-conditioned short-lag pair statistic for synthetic, segmented sequences."""
import math
import numpy as np


def clustering(ectopic, eligible, blocks, lag=5):
    """Positions retain original order. Block IDs distinguish continuous observation segments.

    Ineligible positions cannot be endpoints but retain their positions; block IDs must change
    across gaps or excluded rhythm. The null chooses K eligible vertices uniformly, holding K fixed.
    """
    x = np.asarray(ectopic)
    valid = np.asarray(eligible)
    blocks = np.asarray(blocks)
    if (x.ndim != 1 or x.shape != valid.shape or x.shape != blocks.shape
            or isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)) or lag < 1):
        raise ValueError('Expected aligned one-dimensional arrays and positive lag')
    for values in (x, valid):
        if values.dtype.kind not in 'biuf' or not np.all(np.isfinite(values)) or not np.all((values == 0) | (values == 1)):
            raise ValueError('Beat labels and eligibility must be finite binary values')
    if blocks.dtype.kind not in 'biufUS' or (blocks.dtype.kind in 'f' and not np.all(np.isfinite(blocks))):
        raise ValueError('Block IDs must be finite numeric values or strings')
    x = x.astype(bool)
    valid = valid.astype(bool)
    if np.any(x & ~valid):
        raise ValueError('Ectopic events must be eligible endpoints')
    n, k = int(valid.sum()), int(x.sum())
    # A repeated block label after an interruption would falsely join separate segments.
    seen = set()
    for i, b in enumerate(blocks):
        if i == 0 or b != blocks[i - 1]:
            if b in seen:
                raise ValueError('Block IDs must identify contiguous segments')
            seen.add(b)
    if k < 2:
        return None
    edges = hits = 0
    for d in range(1, min(lag, len(x)-1) + 1):
        allowed = valid[:-d] & valid[d:] & (blocks[:-d] == blocks[d:])
        edges += int(allowed.sum())
        hits += int((allowed & x[:-d] & x[d:]).sum())
    observed = hits / math.comb(k, 2)
    expected = edges / math.comb(n, 2)
    return dict(n=n, k=k, edges=edges, pairs=hits, q=observed,
                expected=expected, excess=observed-expected, degenerate=(k == n))


def block_conditioned_expectation(ectopic, eligible, blocks, lag=5):
    """Expected Q when each block's target count is fixed independently."""
    result = clustering(ectopic, eligible, blocks, lag)
    if result is None:
        return None
    x = np.asarray(ectopic, dtype=bool)
    valid = np.asarray(eligible, dtype=bool)
    blocks = np.asarray(blocks)
    expected_hits = 0.
    for block in np.unique(blocks):
        mask = blocks == block
        n = int((mask & valid).sum())
        k = int((mask & x).sum())
        if n < 2 or k < 2:
            continue
        edges = 0
        for d in range(1, min(lag, len(x)-1) + 1):
            edges += int((valid[:-d] & valid[d:] & mask[:-d] & mask[d:]).sum())
        expected_hits += edges * math.comb(k, 2) / math.comb(n, 2)
    return expected_hits / math.comb(result['k'], 2)
