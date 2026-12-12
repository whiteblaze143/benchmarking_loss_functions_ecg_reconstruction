"""Fixed synthetic null and adjacent-pair alternative; no patient inputs."""
import csv
import importlib.util
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('clustering', root / 'scripts/ectopic_clustering.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(20261212)
rows = []
for n in (100, 200, 300, 500, 750):
    for k in (2, 3, 5, 10, 20, 40):
        q = []; alternative = []; corrupted = []
        for _ in range(1000):
            x = np.zeros(n, bool); x[rng.choice(n, k, replace=False)] = True
            base = m.clustering(x, np.ones(n, bool), np.zeros(n, int), 5)
            q.append(base['excess'])
            # Preserve event count while concentrating an adjacent pair at a random location.
            loc = rng.integers(0, n-1); mask = np.ones(n, bool); mask[loc:loc+2] = False
            y = np.zeros(n, bool); y[loc:loc+2] = True
            y[rng.choice(np.flatnonzero(mask), k-2, replace=False)] = True
            alternative.append(m.clustering(y, np.ones(n, bool), np.zeros(n, int), 5)['excess'])
            # One false-negative annotation; K=2 becomes undefined and is explicitly counted.
            z = x.copy(); z[np.flatnonzero(z)[0]] = False
            r = m.clustering(z, np.ones(n, bool), np.zeros(n, int), 5)
            if r is not None: corrupted.append(r['excess'])
        rows.append(dict(n=n,k=k,draws=1000,seed=20261212,lag=5,
                         theoretical_expected_q=base['expected'], null_excess_mean=np.mean(q),
                         null_excess_sd=np.std(q,ddof=1), null_q_zero_fraction=np.mean(np.array(q)==-base['expected']),
                         adjacent_pair_excess_mean=np.mean(alternative),
                         missing_event_undefined=1000-len(corrupted),
                         missing_event_excess_mean=np.mean(corrupted) if corrupted else ''))
out = root / 'feasibility/SYNTHETIC_MEASUREMENT_VALIDATION.csv'
with out.open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n'); w.writeheader(); w.writerows(rows)
print('wrote', len(rows), 'cells to', out)
