"""Check historical covariates against canonical rhythm intervals without exporting records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("timelines", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    episodes = pd.read_parquet(args.manifest)
    timeline = pd.read_parquet(args.timelines)
    groups = {(str(c), str(r)): g.sort_values("start_sec") for (c, r), g in timeline.groupby(["cohort", "record"])}
    checks = []
    for row in episodes.itertuples(index=False):
        g = groups[(str(row.cohort), str(row.record))]
        onset = float(row.onset_sec)
        previous = g[(g.rhythm == "AF") & (g.end_sec <= onset + 1e-6)]
        af_window = previous[previous.end_sec > onset - 21600 + 1e-6]
        recency = onset - float(af_window.end_sec.max()) if len(af_window) else np.nan
        if len(previous):
            last = previous.iloc[-1]
            unknown = g[(g.rhythm == "unknown") & (g.start_sec < onset) & (g.end_sec > last.end_sec)]
            overlap = np.maximum(0, np.minimum(unknown.end_sec, onset) - np.maximum(unknown.start_sec, last.end_sec)).sum()
            duration = float(last.end_sec - last.start_sec) if overlap <= 1e-6 else np.nan
            index = g.index.get_loc(last.name)
            onset_known = index > 0 and g.iloc[index-1].rhythm == "nonAF" and abs(g.iloc[index-1].end_sec-last.start_sec) <= 1e-6
        else:
            duration = np.nan
            onset_known = False
        checks.append({"cohort": row.cohort,
                       "duration_agrees": bool(np.isclose(duration, row.exact_last_af_dur_sec, atol=1e-4, rtol=0, equal_nan=True)),
                       "recency_agrees": bool(np.isclose(recency, row.w6h_recency_sec, atol=1e-4, rtol=0, equal_nan=True)),
                       "prior_duration_recorded": bool(pd.notna(row.exact_last_af_dur_sec)),
                       "prior_onset_unconfirmed": bool(pd.notna(row.exact_last_af_dur_sec) and not onset_known)})
    result = pd.DataFrame(checks)
    aggregate = result.groupby("cohort").agg(episodes=("duration_agrees", "size"), duration_disagreements=("duration_agrees", lambda x: int((~x).sum())), recency_disagreements=("recency_agrees", lambda x: int((~x).sum())), prior_duration_recorded=("prior_duration_recorded", "sum"), prior_onset_unconfirmed=("prior_onset_unconfirmed", "sum"))
    aggregate.to_csv(args.output)
    print(aggregate.to_string())


if __name__ == "__main__":
    main()
