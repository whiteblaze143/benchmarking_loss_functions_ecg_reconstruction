"""Patient-cluster bootstrap of observed landmark termination probabilities."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from replay_predictive_uncertainty import parent

ROOT = Path(__file__).resolve().parents[1]


def termination_probability(time, event, horizon=1.0):
    order = np.argsort(time)
    t, e = time[order], event[order]
    _, starts, counts = np.unique(t, return_index=True, return_counts=True)
    failures = np.add.reduceat(e, starts)
    at_risk = len(t) - starts
    use = t[starts] <= horizon
    return 1 - np.prod(1 - failures[use] / at_risk[use])


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = data[data.is_strict_6h_manifest]
    rng = np.random.default_rng(2026)
    rows = []
    for minutes in (6, 12, 30, 60, 120):
        sample = data[data.dur_sec > minutes * 60]
        time = sample.dur_sec.to_numpy() / 3600 - minutes / 60
        event = sample.terminated.to_numpy(dtype=int)
        groups = [np.flatnonzero(sample.patient_id.to_numpy() == p) for p in sample.patient_id.unique()]
        point = termination_probability(time, event)
        independent = 1 - KaplanMeierFitter().fit(time, event).predict(1)
        np.testing.assert_allclose(point, independent, atol=1e-12)
        draws = []
        for _ in range(2200):
            idx = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
            draws.append(termination_probability(time[idx], event[idx]))
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append(dict(landmark_minutes=minutes, episodes=len(sample), patients=len(groups),
                         observed=point, lower=lo, upper=hi, draws=len(draws)))
    pd.DataFrame(rows).to_csv(ROOT / "results/landmark_km_patient_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
