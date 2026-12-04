"""Check the other original onset horizons with matched longer histories."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from ambulatory_long_lookback_ablation import BASE, features, matched_frame, support
from ambulatory_history_ablation import compare, tables


def analyze(job):
    frame, hours, horizon = job
    name = f"matched_6h_{hours}h_onset_{horizon}s"
    coverage = support(frame, name, horizon)
    test = [r["cohort"] for r in coverage if min(r["ended"],r["ongoing"]) >= 10
            and min(r["end_patients"],r["ongoing_patients"]) >= 5]
    extended = []
    if len(test) >= 2:
        specs = {}
        contrasts = []
        for h in (6,hours):
            base, density = f"history_{h}h", f"density_{h}h"
            specs[base] = [f"{col}_{h}h" for col in BASE]
            specs[density] = specs[base] + [f"density_{h}h"]
            contrasts.append((base,density))
        contrasts += [("history_6h",f"history_{hours}h"),("density_6h",f"density_{hours}h")]
        result = list(compare(frame,name,specs,contrasts,calibration=True,extended_rows=extended,
                              held_out=test,horizon=horizon))
    else:
        result = []
    return result, extended, coverage, [dict(study=name, tested_cohorts=",".join(test) if result else "")]


if __name__=="__main__":
    x=features()
    jobs=[(matched_frame(x,h),h,horizon) for h in (12,18,24) for horizon in (360,1800,7200,21600)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(analyze,jobs))
    for tag,rows in zip(("prediction","metrics","support","gates"),zip(*results)):
        pd.DataFrame([row for group in rows for row in group]).to_csv(
            tables/f"long_lookback_other_horizons_{tag}.csv",index=False)
