"""Assess raw-history boundary uncertainty in the immediate-transition Cox fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from run_real_data_audit import _fit_cox


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=Path)
    parser.add_argument("timelines", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    episodes = pd.read_parquet(args.episodes)
    timeline = pd.read_parquet(args.timelines)
    groups = {(str(c), str(p), str(r)): g.sort_values("start_sec").reset_index(drop=True)
              for (c, p, r), g in timeline.groupby(["cohort", "patient", "record"], sort=False)}
    mapping = {"IRIDIA-AF": "IRIDIA", "LTAFDB": "LTAFDB", "SHDB-AF": "SHDB"}
    flags = []
    for episode in episodes.itertuples(index=False):
        g = groups[(mapping[episode.cohort], str(episode.patient_id), str(episode.record_id))]
        prior = g[(g.rhythm == "AF") & (g.end_sec <= episode.onset_s + 1e-6)]
        if prior.empty:
            flags.append(False)
            continue
        last = prior.iloc[-1]
        i = int(last.name)
        start_known = i > 0 and g.loc[i-1, "rhythm"] == "nonAF" and abs(g.loc[i-1, "end_sec"]-last.start_sec) <= 1e-6
        unknown = g[(g.rhythm == "unknown") & (g.start_sec < episode.onset_s) & (g.end_sec > last.end_sec)]
        unknown_duration = np.maximum(0, np.minimum(unknown.end_sec, episode.onset_s)-np.maximum(unknown.start_sec, last.end_sec)).sum()
        flags.append(not start_known or unknown_duration > 1e-6)
    episodes["uncertain_prior"] = flags
    data = episodes[episodes.density_defined == 1].copy()
    assert len(data) == 517
    specs = {"burden_adjusted": ["density_10", "burden_10"],
             "history_adjusted": ["density_10", "burden_10", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"]}
    rows = []
    for population, frame in [("all_density_defined", data), ("exclude_uncertain_prior", data[~data.uncertain_prior])]:
        for model, columns in specs.items():
            fitted = _fit_cox(frame, columns, strata=["cohort"], cluster_col="patient_id")
            result = fitted[fitted.term == "density_10"].iloc[0]
            rows.append({"population": population, "model": model, "episodes": int(result.n_ep), "patients": int(result.n_pt),
                         "events": int(result.n_events), "uncertain_prior_excluded": len(data)-len(frame),
                         "hr": result.hr, "ci_low": result.ci_lo, "ci_high": result.ci_hi})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
