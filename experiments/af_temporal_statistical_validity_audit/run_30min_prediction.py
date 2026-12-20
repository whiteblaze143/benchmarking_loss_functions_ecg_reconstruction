"""Evaluate 30-minute sustained-termination prediction on staged raw timelines."""
import argparse
from pathlib import Path

import pandas as pd

from af_audit.loaders import RecordingRecord
from run_real_data_audit import build_episode_table, run_exp4_loco_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timelines", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(args.timelines)
    mapping = {"IRIDIA": "IRIDIA-AF", "LTAFDB": "LTAFDB", "SHDB": "SHDB-AF"}
    records = []
    for (cohort, patient, record), group in data.groupby(["cohort", "patient", "record"], sort=True):
        iv = group[["start_sec", "end_sec", "rhythm"]].rename(columns={"start_sec": "start_s", "end_sec": "end_s", "rhythm": "state"}).copy()
        iv["state"] = iv.state.map({"AF": "AF", "nonAF": "NON_AF", "unknown": "UNKNOWN"})
        if iv.state.isna().any():
            raise ValueError("Unmapped rhythm")
        records.append(RecordingRecord(mapping[cohort], record, patient, float(iv.end_s.max()), iv))
    episodes = build_episode_table(records, tau_s=30., horizon_s=1800.)
    assert len(episodes) == 389 and episodes.patient_id.nunique() == 187
    run_exp4_loco_prediction(episodes, args.output, clock="clockB", subset_name="ALL_EPISODES", horizon_s=1800., n_boot=args.bootstrap)
    print("Thirty-minute predictions complete", flush=True)


if __name__ == "__main__":
    main()
