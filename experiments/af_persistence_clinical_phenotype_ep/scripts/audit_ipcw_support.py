"""Aggregate censoring support on the frozen strict six-hour sample."""
from pathlib import Path

import numpy as np
import pandas as pd

from replay_predictive_uncertainty import parent


def main():
    data = pd.read_parquet(
        parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet",
        columns=["is_strict_6h_manifest", "cohort", "patient_id", "remaining_sec", "terminated"],
    )
    rows = []
    for cohort, group in data[data.is_strict_6h_manifest].groupby("cohort"):
        time = group.remaining_sec.to_numpy(float)
        status = group.terminated.to_numpy(int)
        for horizon in (300, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400):
            _, outcome, untruncated_weight = parent.corrected_ipcw_B_numpy(time, status, horizon, floor=0)
            for floor in (0, 0.01, 0.025, 0.05, 0.10):
                known, _, weight = parent.corrected_ipcw_B_numpy(time, status, horizon, floor=floor)
                effective_n = weight.sum() ** 2 / np.square(weight).sum() if weight.any() else np.nan
                rows.append(dict(
                    cohort=cohort, horizon_sec=horizon, floor=floor, n_episodes=len(group),
                    n_patients=group.patient_id.nunique(),
                    n_patients_with_cases=len(np.unique(group.patient_id.to_numpy()[known & (outcome == 1)])),
                    n_patients_with_controls=len(np.unique(group.patient_id.to_numpy()[known & (outcome == 0)])),
                    n_termination_events_all_followup=int(status.sum()),
                    n_termination_events_by_horizon=int(outcome.sum()),
                    n_known_controls_at_horizon=int((known & (outcome == 0)).sum()),
                    n_censored_before_horizon=int((~known).sum()),
                    n_clipped_weights=int((weight < untruncated_weight).sum()),
                    max_weight=weight.max(), effective_weighted_n=effective_n,
                ))
    pd.DataFrame(rows).to_csv(Path(__file__).resolve().parents[1] / "results/ipcw_support.csv", index=False)


if __name__ == "__main__":
    main()
