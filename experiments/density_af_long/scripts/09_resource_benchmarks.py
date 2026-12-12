"""Stage A task 7: resource benchmark of exact_density on constructed (synthetic) histories.

Each size runs in a fresh subprocess so peak RSS is attributable. Writes RESOURCE_BENCHMARKS.csv.
Agreement: for 100 runs the result is compared with an independent binary-grid oracle at two
resolutions; for every size time-scale invariance (x7) is checked as a numerical-stability test.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "RESOURCE_BENCHMARKS.csv"

CHILD = r"""
import json, resource, sys, time
import numpy as np
sys.path.insert(0, sys.argv[2])
from density_fast import exact_density
n = int(sys.argv[1]); rng = np.random.default_rng(20261213)
gaps = rng.integers(2, 30, n); lens = rng.integers(1, 20, n)
starts = np.cumsum(np.r_[0, (gaps + lens)[:-1]]) + 5
spans = np.column_stack((starts, starts + lens)).astype(float)
duration = float(spans[-1, 1] + 50)
t = time.perf_counter(); d = exact_density(spans, duration); wall = time.perf_counter() - t
d7 = exact_density(spans * 7, duration * 7)
print(json.dumps(dict(n_runs=n, n_intervals=2 * n + 1, candidate_pairs=n * (n + 1) // 2, density=d,
                      scale_invariance_abs_diff=abs(d - d7), wall_seconds=wall,
                      peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)))
"""


def oracle_check():
    import importlib.util
    import numpy as np
    sys.path.insert(0, str(HERE.parents[1] / "af_density_termination"))
    from density_fast import exact_density
    spec = importlib.util.spec_from_file_location("t", HERE.parent / "tests/test_synthetic.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    rng = np.random.default_rng(20261213)
    n = 100
    gaps = rng.integers(2, 6, n)
    lens = rng.integers(1, 5, n)
    starts = np.cumsum(np.r_[0, (gaps + lens)[:-1]]) + 2
    spans = np.column_stack((starts, starts + lens)).astype(float)
    duration = float(spans[-1, 1] + 5)
    exact = exact_density(spans, duration)
    res = {}
    for scale in (10, 40):
        binary = np.zeros(int(duration * scale))
        for a, b in spans:
            binary[int(a * scale):int(b * scale)] = 1
        res[scale] = abs(exact - t.grid_oracle(binary))
    return exact, res


def main():
    rows = []
    exact, oracle = oracle_check()
    for n in (100, 500, 1000, 2500, 5000):
        proc = subprocess.run([sys.executable, "-c", CHILD, str(n), str(HERE.parents[1] / "af_density_termination")],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            rows.append(dict(n_runs=n, failure=proc.stderr.strip().splitlines()[-1] if proc.stderr else "unknown"))
            continue
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        if n == 100:
            r["oracle_abs_diff_scale10"] = oracle[10]
            r["oracle_abs_diff_scale40"] = oracle[40]
            r["oracle_reference_density_100run_case"] = exact
        rows.append(r)
        print(r, flush=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
