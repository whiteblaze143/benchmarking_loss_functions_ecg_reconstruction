"""Stage raw-annotation intervals locally for aggregate eligibility accounting."""
import argparse
from pathlib import Path

import pandas as pd
from af_audit.loaders import load_all_three_cohorts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("iridia", type=Path)
    parser.add_argument("shdb", type=Path)
    parser.add_argument("ltafdb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = load_all_three_cohorts(args.iridia, args.shdb, args.ltafdb, atach_mode="non_af")
    parts = []
    for record in records:
        frame = record.intervals.rename(columns={"start_s": "start_sec", "end_s": "end_sec", "state": "rhythm"}).copy()
        frame["rhythm"] = frame.rhythm.map({"AF": "AF", "NON_AF": "nonAF", "UNKNOWN": "unknown"})
        if frame.rhythm.isna().any():
            raise ValueError("Unrecognized rhythm")
        frame["cohort"] = {"IRIDIA-AF": "IRIDIA", "SHDB-AF": "SHDB", "LTAFDB": "LTAFDB"}[record.cohort]
        frame["record"] = record.record_id
        frame["patient"] = record.patient_id
        parts.append(frame)
    pd.concat(parts, ignore_index=True).to_parquet(args.output, index=False)
    print(f"Staged {len(records)} recordings in private local storage")


if __name__ == "__main__":
    main()
