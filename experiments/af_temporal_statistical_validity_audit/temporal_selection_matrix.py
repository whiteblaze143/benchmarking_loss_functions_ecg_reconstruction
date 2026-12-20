"""Summarize naturally eligible known-onset AF episodes over temporal requirements."""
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
    thresholds = [0, 30, 60, 120, 300, 360, 600, 900, 1800, 3600]
    windows = [0, 1800, 3600, 7200, 10800, 14400, 21600, 28800, 43200, 86400, 172800, 259200]
    summaries = {}
    natural = {}
    for (cohort, patient, record), group in data.groupby(["cohort", "patient", "record"], sort=False):
        g = group.sort_values("start_sec").reset_index(drop=True)
        start = g.start_sec.to_numpy(float)
        end = g.end_sec.to_numpy(float)
        rhythm = g.rhythm.to_numpy()
        for i in np.flatnonzero(rhythm == "AF"):
            if i == 0 or rhythm[i-1] != "nonAF" or abs(end[i-1]-start[i]) > 1e-6:
                continue
            onset, duration = start[i], end[i]-start[i]
            event = i+1 < len(g) and rhythm[i+1] == "nonAF" and abs(start[i+1]-end[i]) <= 1e-6
            for threshold in thresholds:
                if duration > threshold + 1e-6:
                    item = natural.setdefault((cohort, threshold), {"episodes": 0, "patients": set()})
                    item["episodes"] += 1
                    item["patients"].add(patient)
            for window in windows:
                left = onset-window
                overlap = np.maximum(0, np.minimum(end, onset)-np.maximum(start, left))
                coverage = window == 0 or (abs(overlap.sum()-window) <= 1e-5 and overlap[rhythm == "unknown"].sum() <= 1e-6)
                if not coverage:
                    continue
                burden = overlap[rhythm == "AF"].sum()
                runs = int(((overlap > 1e-6) & (rhythm == "AF")).sum())
                for threshold in thresholds:
                    if duration <= threshold + 1e-6:
                        continue
                    key = (cohort, threshold, window)
                    if key not in summaries:
                        summaries[key] = {"patients": set(), "episodes": 0, "events": 0, "censored": 0, "positive_burden": 0, "density_undefined": 0, "single_run": 0, "events_1h": 0, "censored_lt_1h": 0}
                    item = summaries[key]
                    item["patients"].add(patient)
                    item["episodes"] += 1
                    item["events"] += int(event)
                    item["censored"] += int(not event)
                    if window:
                        item["positive_burden"] += int(burden > 1e-6)
                        item["density_undefined"] += int(burden <= 1e-6 or burden >= window-1e-6)
                        item["single_run"] += int(runs == 1)
                    item["events_1h"] += int(event and duration-threshold <= 3600)
                    item["censored_lt_1h"] += int(not event and duration-threshold < 3600)
    rows = []
    for cohort in ["IRIDIA", "LTAFDB", "SHDB"]:
        for threshold in thresholds:
            for window in windows:
                item = summaries.get((cohort, threshold, window), {})
                n = item.get("episodes", 0)
                known = n-item.get("censored_lt_1h", 0)
                rows.append({"cohort": cohort, "persistence_sec": threshold, "history_sec": window,
                             "natural_episodes": natural.get((cohort, threshold), {}).get("episodes", 0),
                             "natural_patients": len(natural.get((cohort, threshold), {}).get("patients", set())),
                             "eligible_episodes": n, "eligible_patients": len(item.get("patients", set())),
                             "events": item.get("events", 0), "censored": item.get("censored", 0),
                             "positive_prior_af": item.get("positive_burden", 0) if window else None,
                             "density_undefined": item.get("density_undefined", 0) if window else None,
                             "single_prior_run": item.get("single_run", 0) if window else None,
                             "termination_within_1h_observed": item.get("events_1h", 0),
                             "censored_before_1h": item.get("censored_lt_1h", 0),
                             "one_hour_observed_prevalence": item.get("events_1h", 0)/known if known else None})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} cohort-threshold-window rows")


if __name__ == "__main__":
    main()
