"""Synthetic overlay timing and 60-second 500 Hz HDF5 chunk memory benchmark."""
import csv
import importlib.util
import resource
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('intervals', root / 'scripts/01_build_intervals.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
intervals = [(float(i), float(i + 1), 'af' if i % 2 else 'nonaf') for i in range(10000)]
exclusions = [(i * 10 + .25, i * 10 + .75) for i in range(1000)]
start = time.perf_counter()
out = mod.apply_unknown_intervals(intervals, exclusions)
seconds = time.perf_counter() - start
assert sum(b-a for a, b, _ in out if _ == 'unknown') == 500
rows = [dict(benchmark='sorted_sweep', inputs=len(intervals), exclusions=len(exclusions),
             chunk_samples='', wall_seconds=seconds, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)]
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / 'synthetic.h5'
    with h5py.File(p, 'w') as f:
        ds = f.create_dataset('ECG', (3_000_000, 1), dtype='f8', chunks=(30_000, 1), fillvalue=1.)
        ds[0:30000] = 1.
    start = time.perf_counter()
    with h5py.File(p) as f:
        ds = f['ECG']
        for i in range(0, len(ds), 30_000):
            assert np.isfinite(ds[i:i + 30_000, 0]).all()
    rows.append(dict(benchmark='synthetic_hdf5_chunk_scan_500hz', inputs=len(ds), exclusions='',
                     chunk_samples=30000, wall_seconds=time.perf_counter()-start,
                     peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
with (root / 'RESOURCE_INTERVAL_BENCHMARKS.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
