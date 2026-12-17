"""Aggregate support for early-to-late atrial candidate trajectories."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from replay_predictive_uncertainty import parent

KEY = ["cohort", "patient_id", "record", "onset_sec"]


def trajectories(windows):
    minute = windows[(windows.end_sec - windows.start_sec).eq(60)]
    rows = []
    for key, episode in minute.groupby(KEY):
        good = episode[episode.status.eq("automatic_candidate")].sort_values("start_sec")
        rates = 60 * good.median_candidate_hz.to_numpy()
        early = good[good.start_sec < 120]
        late = good[good.start_sec >= 240]
        change = 60 * (late.median_candidate_hz.median() - early.median_candidate_hz.median())
        slope = (theilslopes(rates, good.start_sec.to_numpy() / 60).slope
                 if len(good) >= 3 and not early.empty and not late.empty else np.nan)
        rows.append(dict(zip(KEY, key), accepted_minute_windows=len(good), early_late_available=pd.notna(change),
                         trajectory_slope_available=pd.notna(slope),
                         early_late_afr_change=change, afr_slope_fpm_per_min=slope,
                         median_candidate_afr=np.median(rates) if len(rates) else np.nan,
                         termination_60min=bool(episode.termination_60min.iloc[0])))
    return pd.DataFrame(rows)


def main():
    windows = pd.read_csv(parent.MULTI_LOCAL / "early_ecg_candidates_private.csv")
    episode = trajectories(windows)
    summary = episode.groupby(["cohort", "accepted_minute_windows", "early_late_available",
                               "trajectory_slope_available"], as_index=False).agg(
        episodes=("patient_id", "size"), patients=("patient_id", "nunique"),
        terminations_60min=("termination_60min", "sum"),
        median_early_late_afr_change=("early_late_afr_change", "median"),
        median_afr_slope_fpm_per_min=("afr_slope_fpm_per_min", "median"),
    )
    summary.loc[summary.patients < 5, ["median_early_late_afr_change", "median_afr_slope_fpm_per_min"]] = np.nan
    output = Path(__file__).resolve().parents[1] / "results"
    summary.to_csv(output / "early_ecg_trajectory_support.csv", index=False)


if __name__ == "__main__":
    main()
