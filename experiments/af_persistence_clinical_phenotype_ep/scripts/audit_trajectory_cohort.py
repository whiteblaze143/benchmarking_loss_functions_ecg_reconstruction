"""Aggregate exploratory candidate trajectory change with patient-cluster uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd
from replay_predictive_uncertainty import parent
from summarize_early_ecg_trajectories import trajectories

ROOT = Path(__file__).resolve().parents[1]


def main():
    episodes = trajectories(pd.read_csv(parent.MULTI_LOCAL/'early_ecg_candidates_private.csv'))
    episodes = episodes[episodes.trajectory_slope_available]
    rng = np.random.default_rng(2026)
    rows = []
    for cohort, sample in episodes.groupby('cohort'):
        groups = [group for _, group in sample.groupby('patient_id')]
        for metric in ('early_late_afr_change', 'afr_slope_fpm_per_min'):
            row = dict(cohort=cohort, metric=metric, episodes=len(sample), patients=len(groups))
            if len(groups) < 5:
                row.update(median=np.nan, lower=np.nan, upper=np.nan, draws=0)
            else:
                values = [group[metric].to_numpy() for group in groups]
                point = np.median(np.concatenate(values))
                draws = [np.median(np.concatenate([values[j] for j in rng.integers(len(values), size=len(values))]))
                         for _ in range(2200)]
                lo, hi = np.quantile(draws, [.025, .975])
                row.update(median=point, lower=lo, upper=hi, draws=len(draws))
            rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'results/early_ecg_trajectory_cohort.csv', index=False)


if __name__ == '__main__':
    main()
