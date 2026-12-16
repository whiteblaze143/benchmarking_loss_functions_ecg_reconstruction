"""Compare frozen episode manifests locally and emit aggregate discrepancies."""
import argparse
from pathlib import Path

import pandas as pd

KEY = ["cohort", "patient_id", "record", "onset_sec"]
FIELDS = {
    "offset_sec": "offset_sec", "dur_sec": "dur_sec", "remaining_sec": "remaining_sec",
    "terminated": "terminated", "event_60m": "event_60m",
    "censored_before_60m": "censored_before_60m", "resolved_60m": "resolved_60min_outcome",
    "burden_known_6h": "w6h_burden", "density_strict100_6h": "w6h_density",
    "n_runs_6h": "w6h_runs", "w6h_longest_share_fill": "w6h_longest_share_fill",
    "exact_last_af_dur_sec": "exact_last_af_dur_sec", "w6h_recency_sec": "w6h_recency_sec",
    "f4_n_prior_resolved_60m": "f4_n_prior_resolved_60m",
    "f4_n_prior_term_60m": "f4_n_prior_term_60m",
    "f4_n_prior_nonterm_60m": "f4_n_prior_nonterm_60m",
    "w6h_zero": "w6h_zero", "has_prior_af": "has_prior_af",
}


def compare(current, locked):
    for frame in (current, locked):
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Episode keys must be complete and unique")
    joined = current.merge(locked, on=KEY, how="outer", validate="one_to_one",
                           suffixes=("_current", "_locked"), indicator=True)
    counts = joined["_merge"].value_counts()
    paired = joined[joined["_merge"] == "both"]
    rows = []
    for current_name, locked_name in FIELDS.items():
        a = paired[current_name + ("_current" if current_name in locked.columns else "")]
        b = paired[locked_name + ("_locked" if locked_name in current.columns else "")]
        difference = (a.astype(float) - b.astype(float)).abs()
        missing = a.isna() ^ b.isna()
        rows.append({"current_field": current_name, "locked_field": locked_name,
                     "paired": len(paired), "current_only": counts.get("left_only", 0),
                     "locked_only": counts.get("right_only", 0),
                     "missing_disagreements": int(missing.sum()),
                     "numeric_disagreements": int((difference > 1e-8).sum()),
                     "max_absolute_difference": difference.max()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("locked", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    current = pd.read_parquet(args.current, columns=[*KEY, *FIELDS, "is_strict_6h_manifest"])
    locked = pd.read_parquet(args.locked, columns=[*KEY, *FIELDS.values()])
    result = compare(current.loc[current["is_strict_6h_manifest"]], locked)
    result.to_csv(args.output, index=False)
    if result[["current_only", "locked_only", "missing_disagreements", "numeric_disagreements"]].to_numpy().any():
        raise SystemExit("Strict parity failed. See the aggregate discrepancy report.")
