"""Combine completed one-hour sensitivity analyses with their eligible denominators."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    root = parser.parse_args().artifact
    contexts = [f"context_{n}{suffix}" for n in (512, 1024, 2048)
                for suffix in ("", "_patient_balanced")]
    subgroups = ["landmark_360", "landmark_1800", "multi-run", "one-episode-per-patient",
                 "exclude-high-contributors"]
    windows = ["history_3h", "history_6h_matched_to_3h",
               "history_12h", "history_6h_matched_to_12h"]
    parts = []
    for stage in ["core", *contexts, *subgroups, *windows, "source_annotation"]:
        folder = root / stage
        if not (folder / "paired_bootstrap_results.csv").is_file():
            continue
        results = pd.read_csv(folder / "density_incremental_value.csv").query(
            "cohort == 'Pooled' and horizon == 3600 and spec_base == 'history'")
        parts.append(results.assign(analysis=stage))
    assert parts
    combined = pd.concat(parts, ignore_index=True)
    combined.to_csv(root / "sensitivity_summary_available.csv", index=False)
    landmark = combined[combined.analysis.str.startswith("landmark_")]
    if not landmark.empty:
        landmark.to_csv(root / "landmark_analysis_results.csv", index=False)


if __name__ == "__main__":
    main()
