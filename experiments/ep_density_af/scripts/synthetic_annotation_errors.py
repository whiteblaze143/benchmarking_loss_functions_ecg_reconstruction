"""Fixed synthetic single-label perturbations; not a clinical annotation-error model."""
import csv
import importlib.util
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('clustering', root / 'scripts/ectopic_clustering.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(20261213)
rows = []
for n in (100, 200, 300, 500, 750):
    for k in (2, 3, 5, 10, 20, 40):
        false_negative, false_positive, lost = [], [], 0
        for _ in range(1000):
            x = np.zeros(n, bool); x[rng.choice(n, k, replace=False)] = True
            valid = np.ones(n, bool); blocks = np.zeros(n, int)
            base = m.clustering(x, valid, blocks)['excess']
            miss = x.copy(); miss[rng.choice(np.flatnonzero(x))] = False
            result = m.clustering(miss, valid, blocks)
            if result is None: lost += 1
            else: false_negative.append(abs(result['excess'] - base))
            extra = x.copy(); extra[rng.choice(np.flatnonzero(~x))] = True
            result = m.clustering(extra, valid, blocks)
            false_positive.append(abs(result['excess'] - base))
        rows.append(dict(n=n,k=k,lag=5,draws=1000,seed=20261213,
                         missed_event_undefined=lost,
                         missed_event_median_abs_change=np.median(false_negative) if false_negative else '',
                         missed_event_p95_abs_change=np.quantile(false_negative,.95) if false_negative else '',
                         added_event_median_abs_change=np.median(false_positive),
                         added_event_p95_abs_change=np.quantile(false_positive,.95)))
with (root/'feasibility/SYNTHETIC_ANNOTATION_ERROR_SENSITIVITY.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
print('Synthetic error perturbation: 30 cells of 1000 draws')
