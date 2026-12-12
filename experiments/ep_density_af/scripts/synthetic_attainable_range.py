"""Regenerate the 30-cell deterministic, single-block attainable-range table."""
import csv
from math import comb
from pathlib import Path
from attainable_range import bounds

output = Path(__file__).resolve().parents[1] / 'feasibility/SYNTHETIC_ATTAINABLE_RANGE.csv'
with output.open('w', newline='') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(['n', 'k', 'lag', 'min_pairs', 'max_pairs', 'min_q', 'max_q',
                     'null_mean_q', 'min_excess', 'max_excess'])
    for n in (100, 200, 300, 500, 750):
        for k in (2, 3, 5, 10, 20, 40):
            lag = 5
            result = bounds([True] * n, [0] * n, k, lag)
            expected = sum(n - d for d in range(1, lag + 1)) / comb(n, 2)
            writer.writerow([n, k, lag, result['min_pairs'], result['max_pairs'],
                             result['min_q'], result['max_q'], expected,
                             result['min_q'] - expected, result['max_q'] - expected])
