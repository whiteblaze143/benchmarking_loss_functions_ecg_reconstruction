"""Check frozen feature values and landmark arithmetic against source columns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.manifest)
    expected = {
        "w6h_log_runs": np.log1p(data.w6h_runs),
        "w6h_log_recency": np.log1p(data.w6h_recency_sec.fillna(21600)),
        "log_exact_last_dur": np.log1p(data.exact_last_af_dur_sec.fillna(0)),
        "has_prior_af": data.exact_last_af_dur_sec.notna().astype(float),
        "landmark_sec": data.onset_sec + 360,
        "remaining_sec": data.dur_sec - 360,
    }
    rows = []
    for name, reference in expected.items():
        diff = (data[name] - reference).abs()
        rows.append({"feature": name, "rows": len(data), "mismatches": int((diff > 1e-8).sum()),
                     "missing_comparisons": int(diff.isna().sum()), "max_abs_difference": diff.max()})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    if any(row["mismatches"] or row["missing_comparisons"] for row in rows):
        raise ValueError("Feature or landmark check failed; inspect the output table")


if __name__ == "__main__":
    main()
