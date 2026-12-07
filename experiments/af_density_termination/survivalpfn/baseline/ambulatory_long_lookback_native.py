"""Evaluate each longer window on its own eligible episodes."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ambulatory_history_ablation import compare, tables
from ambulatory_long_lookback_ablation import BASE, features, support


def analyze(job):
    frame, hours = job
    name = f"native_{hours}h"
    extra, rows, coverage, gates = [], [], [], []
    for last_only in (False,True):
        group = frame[frame.available.eq(1)] if last_only else frame
        label = name + "_completed_prior" if last_only else name
        counts = support(group,label)
        coverage.extend(counts)
        held = [r["cohort"] for r in counts if min(r["ended"], r["ongoing"]) >= 10
                and min(r["end_patients"], r["ongoing_patients"]) >= 5]
        if len(held) >= 2:
            specs = ({"history":BASE,"last":BASE+["last"],"last_density":BASE+["last","density"]}
                     if last_only else {"history":BASE,"density":BASE+["density"]})
            pairs = [("history","last"),("last","last_density")] if last_only else [("history","density")]
            rows.extend(compare(group,label,specs,pairs,calibration=True,extended_rows=extra,held_out=held))
        gates.append(dict(study=label,tested_cohorts=",".join(held) if len(held)>=2 else ""))
    return rows, extra, coverage, gates


if __name__ == "__main__":
    x=features().query("status == 'defined'")
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(analyze,[(g,h) for h,g in x.groupby("hours")]))
    for tag,rows in zip(("prediction","metrics","support","gates"),zip(*results)):
        pd.DataFrame([row for group in rows for row in group]).to_csv(
            tables/f"long_lookback_native_{tag}.csv",index=False)
