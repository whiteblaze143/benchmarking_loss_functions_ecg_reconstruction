"""Landmark-specific Kaplan–Meier termination estimates with patient bootstrap."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def event_probability(time, event, horizon):
    order = np.argsort(time, kind="stable")
    t, e = time[order], event[order]
    unique, first, counts = np.unique(t, return_index=True, return_counts=True)
    failures = np.add.reduceat(e.astype(int), first)
    risk = len(t) - first
    within = unique <= horizon
    survival = float(np.prod(1-failures[within]/risk[within]))
    if unique[-1] < horizon and survival > 1e-12:
        return np.nan
    return 1-survival


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timelines", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    data = pd.read_parquet(args.timelines)
    data = data[data.cohort.isin(["IRIDIA", "SHDB", "LTAFDB"])]
    records = []
    for (cohort, patient, record), group in data.groupby(["cohort", "patient", "record"], sort=False):
        g = group.sort_values("start_sec").reset_index(drop=True)
        starts, ends, states = g.start_sec.to_numpy(float), g.end_sec.to_numpy(float), g.rhythm.to_numpy()
        for i in np.flatnonzero(states == "AF"):
            if i == 0 or states[i-1] != "nonAF" or abs(ends[i-1]-starts[i]) > 1e-6:
                continue
            overlap = np.maximum(0., np.minimum(ends, starts[i])-np.maximum(starts, starts[i]-21600.))
            if abs(overlap.sum()-21600.) > 1e-5 or overlap[states == "unknown"].sum() > 1e-6:
                continue
            event = i+1 < len(g) and states[i+1] == "nonAF" and abs(starts[i+1]-ends[i]) <= 1e-6
            records.append({"cohort": cohort, "patient": f"{cohort}:{patient}", "duration": ends[i]-starts[i], "event": event})
    data = pd.DataFrame(records)
    thresholds = [0, 30, 60, 120, 300, 360, 600, 900, 1800, 3600]
    rows = []
    for threshold in thresholds:
        for scope in ["IRIDIA", "LTAFDB", "SHDB", "POOLED"]:
            eligible = data[(data.duration > threshold+1e-6) & ((data.cohort == scope) if scope != "POOLED" else True)].reset_index(drop=True)
            if eligible.empty:
                continue
            times = eligible.duration.to_numpy()-threshold
            events = eligible.event.to_numpy(bool)
            patient_groups = [[part.index.to_numpy() for _, part in cohort.groupby("patient", sort=True)] for _, cohort in eligible.groupby("cohort", sort=True)]
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, threshold, len(scope)]))
            draws = [np.concatenate([cohort[i] for cohort in patient_groups for i in rng.integers(len(cohort), size=len(cohort))]) for _ in range(args.bootstrap)]
            for horizon in [1800, 3600]:
                point = event_probability(times, events, horizon)
                boot = np.asarray([event_probability(times[ix], events[ix], horizon) for ix in draws])
                boot = boot[np.isfinite(boot)]
                lo, hi = np.quantile(boot, [.025, .975]) if len(boot) >= 20 else (np.nan, np.nan)
                rows.append({"scope": scope, "landmark_sec": threshold, "horizon_sec": horizon,
                             "episodes": len(eligible), "patients": eligible.patient.nunique(), "events_by_horizon": int((events & (times <= horizon)).sum()),
                             "censored_before_horizon": int((~events & (times < horizon)).sum()),
                             "km_termination": point, "ci_low": lo, "ci_high": hi,
                             "bootstrap_valid": len(boot), "bootstrap_requested": args.bootstrap, "seed": args.seed})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
