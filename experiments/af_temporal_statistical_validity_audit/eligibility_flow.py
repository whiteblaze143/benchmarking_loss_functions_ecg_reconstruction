"""Aggregate source timeline AF onset and locked eligibility categories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timelines", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.timelines)
    data = data[data.cohort.isin(["IRIDIA", "LTAFDB", "SHDB"])]
    stats = {}
    for (cohort, patient, record), group in data.groupby(["cohort", "patient", "record"], sort=False):
        g = group.sort_values("start_sec").reset_index(drop=True)
        item = stats.setdefault(cohort, {"patients": set(), "recordings": 0, "recording_seconds": 0., "categories": {}})
        item["patients"].add(patient)
        item["recordings"] += 1
        item["recording_seconds"] += float((g.end_sec-g.start_sec).sum())
        starts = g.start_sec.to_numpy(float)
        ends = g.end_sec.to_numpy(float)
        rhythm = g.rhythm.to_numpy()
        for i in np.flatnonzero(rhythm == "AF"):
            duration = ends[i]-starts[i]
            contiguous_previous = i > 0 and abs(ends[i-1]-starts[i]) <= 1e-6
            if i == 0:
                category = "AF_at_recording_start"
            elif not contiguous_previous or rhythm[i-1] != "nonAF":
                category = "AF_after_unknown_or_gap"
            elif duration <= 360 + 1e-6:
                category = "known_onset_at_most_6min"
            else:
                overlap = np.maximum(0, np.minimum(ends, starts[i])-np.maximum(starts, starts[i]-21600))
                if starts[i]-21600 < starts[0]-1e-6 or abs(overlap.sum()-21600) > 1e-5:
                    category = "known_onset_gt6min_insufficient_coverage"
                elif overlap[rhythm == "unknown"].sum() > 1e-6:
                    category = "known_onset_gt6min_unknown_history"
                else:
                    n_runs = int(((overlap > 1e-6) & (rhythm == "AF")).sum())
                    category = ("eligible_no_prior_af" if n_runs == 0 else "eligible_single_prior_run" if n_runs == 1 else "eligible_multiple_prior_runs")
            event = i+1 < len(g) and rhythm[i+1] == "nonAF" and abs(starts[i+1]-ends[i]) <= 1e-6
            entry = item["categories"].setdefault(category, {"episodes": 0, "patients": set(), "events": 0, "censored": 0})
            entry["episodes"] += 1
            entry["patients"].add(patient)
            entry["events"] += int(event)
            entry["censored"] += int(not event)
    rows = []
    categories = ["AF_at_recording_start", "AF_after_unknown_or_gap", "known_onset_at_most_6min",
                  "known_onset_gt6min_insufficient_coverage", "known_onset_gt6min_unknown_history",
                  "eligible_no_prior_af", "eligible_single_prior_run", "eligible_multiple_prior_runs"]
    for cohort, item in stats.items():
        for category in categories:
            values = item["categories"].get(category, {"episodes": 0, "patients": set(), "events": 0, "censored": 0})
            rows.append({"cohort": cohort, "category": category, "episodes": values["episodes"],
                         "patients": len(values["patients"]), "events": values["events"], "censored": values["censored"],
                         "cohort_recordings": item["recordings"], "cohort_patients": len(item["patients"]),
                         "cohort_recording_hours": item["recording_seconds"]/3600})
    pd.DataFrame(rows).sort_values(["cohort", "category"]).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
