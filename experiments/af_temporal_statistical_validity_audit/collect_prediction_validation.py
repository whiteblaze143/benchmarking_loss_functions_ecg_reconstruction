"""Collect completed held-out prediction metrics with patient denominators."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [(args.audit, "immediate", "ALL_EPISODES", "clockB", 1),
             (args.audit, "immediate", "ALL_EPISODES", "clockA", 1),
             (args.audit, "immediate", "DENSITY_DEFINED_ONLY", "clockB", 1),
             (args.audit / "sustained_30min", "sustained30_whole_trajectory", "ALL_EPISODES", "clockB", .5)]
    cases.extend((args.audit / "tau30s_primary", "sustained30_whole_trajectory", "ALL_EPISODES", "clockB", h) for h in [1, 2, 4, 6])
    rows = []
    for root, endpoint, subset, clock, hours in cases:
        time_tag = "30m" if hours == .5 else f"{hours}h"
        tag = f"{subset}_{clock}_{time_tag}"
        metrics = pd.read_csv(root / f"exp4_loco_metrics_{tag}.csv")
        predictions = pd.read_parquet(root / f"exp4_loco_predictions_{tag}.parquet")
        counts = predictions.groupby("cohort").agg(episodes=("patient_id", "size"), patients=("patient_id", "nunique"))
        for row in metrics.to_dict("records"):
            scope = row["scope"]
            row["endpoint_definition"] = endpoint
            row["prediction_hours"] = hours
            row["n_episodes_total"] = len(predictions) if scope in ("MACRO", "POOLED") else int(counts.loc[scope, "episodes"])
            row["n_patients_total"] = predictions.patient_id.nunique() if scope in ("MACRO", "POOLED") else int(counts.loc[scope, "patients"])
            row["clock_definition"] = "hours after six-minute landmark" if clock == "clockB" else "hours after onset"
            row["source_file"] = f"{root.name}/exp4_loco_metrics_{tag}.csv"
            rows.append(row)
    result = pd.DataFrame(rows)
    assert len(result) == 560
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} rows")


if __name__ == "__main__":
    main()
