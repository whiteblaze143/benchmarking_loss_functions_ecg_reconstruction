"""Map the existing MIMIC-III pilot replay to the ambulatory feature contract."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["density", "burden", "log_runs", "log_recency", "longest_share"]
KEY = ["estimator", "subject_id", "wf_filename", "start_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.replay_csv)
    assert not rows.duplicated(KEY).any()
    assert np.allclose(rows.end_s - rows.start_s, rows.dur_s, atol=1e-6, rtol=0)
    rows["log_runs"] = np.log1p(rows.run_count)
    rows["log_recency"] = np.log1p(rows.recency_s)
    rows["duration"] = rows.dur_s
    rows["terminated"] = rows.has_off
    rows["patient"] = "MIMIC:" + rows.subject_id.astype(str)
    rows["eligible"] = rows.has_ons & rows.duration.gt(0) & np.isfinite(rows[FEATURES]).all(axis=1)
    eligible = rows[rows.eligible].copy()
    assert np.allclose(eligible.window_end_s - eligible.window_start_s, 21600, atol=1e-6)
    assert eligible.window_end_s.le(eligible.start_s + 1e-6).all()
    assert np.allclose(eligible.start_s - eligible.window_end_s, eligible.lag_s, atol=1e-6)
    eligible.to_parquet(args.out / "pilot_eligible_six_hour_histories.parquet", index=False)
    summary = []
    for estimator, data in rows.groupby("estimator"):
        for landmark in (0, 360, 1800):
            subset = data[data.eligible & data.duration.gt(landmark)]
            summary.append(dict(estimator=estimator, landmark_seconds=landmark, episodes=len(subset),
                                patients=subset.patient.nunique(), observed_detector_offsets=subset.terminated.sum(),
                                right_censored=(~subset.terminated).sum(),
                                median_prefix_lag_seconds=subset.lag_s.median()))
    pd.DataFrame(summary).to_csv(args.out / "pilot_endpoint_support.csv", index=False)


if __name__ == "__main__":
    main()
