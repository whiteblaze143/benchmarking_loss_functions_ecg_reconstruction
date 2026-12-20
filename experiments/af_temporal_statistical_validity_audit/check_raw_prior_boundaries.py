"""Assess previous AF duration and intervening unknown rhythm in raw timelines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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
    rows = []
    for episode in episodes.itertuples(index=False):
        g = groups[(mapping[episode.cohort], str(episode.patient_id), str(episode.record_id))]
        prior = g[(g.rhythm == "AF") & (g.end_sec <= episode.onset_s + 1e-6)]
        if prior.empty:
            rows.append({"cohort": episode.cohort, "prior": False, "duration_match": abs(episode.prev_af_dur_s) < 1e-6,
                         "onset_unknown": False, "unknown_since_prior": False})
            continue
        last = prior.iloc[-1]
        idx = int(last.name)
        known_start = idx > 0 and g.loc[idx-1, "rhythm"] == "nonAF" and abs(g.loc[idx-1, "end_sec"] - last.start_sec) <= 1e-6
        unknown = g[(g.rhythm == "unknown") & (g.start_sec < episode.onset_s) & (g.end_sec > last.end_sec)]
        overlap = np.maximum(0, np.minimum(unknown.end_sec, episode.onset_s) - np.maximum(unknown.start_sec, last.end_sec)).sum()
        rows.append({"cohort": episode.cohort, "prior": True,
                     "duration_match": abs(episode.prev_af_dur_s-(last.end_sec-last.start_sec)) < 1e-4,
                     "onset_unknown": not known_start, "unknown_since_prior": overlap > 1e-6})
    result = pd.DataFrame(rows)
    summary = result.groupby("cohort").agg(episodes=("prior", "size"), prior_recorded=("prior", "sum"),
                                            prior_onset_unknown=("onset_unknown", "sum"), unknown_after_prior=("unknown_since_prior", "sum"),
                                            duration_disagreements=("duration_match", lambda x: int((~x).sum())))
    summary.to_csv(args.output)
    print(summary.to_string())


if __name__ == "__main__":
    main()
