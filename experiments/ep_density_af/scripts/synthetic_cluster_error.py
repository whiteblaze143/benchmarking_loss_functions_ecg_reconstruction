"""Descriptive one-label sensitivity on constructed clusters; no patient input."""
import csv
from math import comb
from pathlib import Path
import numpy as np


def pair_fraction(positions, lag):
    """Count nearby unordered pairs independently using sorted target positions."""
    positions = sorted(positions)
    k = len(positions)
    if k < 2:
        return None
    return sum(b - a <= lag for i, a in enumerate(positions) for b in positions[i+1:]) / comb(k, 2)


def simulate(n, k, lag, draws, rng):
    missing, extra, undefined = [], [], 0
    for _ in range(draws):
        start = int(rng.integers(n - k + 1))
        positions = np.arange(start, start+k)
        base = pair_fraction(positions, lag)
        missed = np.delete(positions, rng.integers(k))
        value = pair_fraction(missed, lag)
        if value is None:
            undefined += 1
        else:
            missing.append(abs(value-base))
        # Sample a non-target position, preserving the original beat clock.
        candidates = np.r_[np.arange(start), np.arange(start+k, n)]
        added = np.r_[positions, rng.choice(candidates)]
        extra.append(abs(pair_fraction(added, lag)-base))
    return {'missing_undefined': undefined,
            'missing_median_abs_change': float(np.median(missing)) if missing else '',
            'missing_p95_abs_change': float(np.quantile(missing, .95)) if missing else '',
            'extra_median_abs_change': float(np.median(extra)),
            'extra_p95_abs_change': float(np.quantile(extra, .95))}


def main():
    path = Path(__file__).resolve().parents[1] / 'feasibility/SYNTHETIC_CLUSTER_ERROR_SENSITIVITY.csv'
    rng = np.random.default_rng(20261214)
    rows = []
    for n in (100, 200, 300, 500, 750):
        for k in (2, 3, 5, 10, 20, 40):
            rows.append({'n': n, 'k': k, 'lag': 5, 'draws': 1000, 'seed': 20261214,
                         **simulate(n, k, 5, 1000, rng)})
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
