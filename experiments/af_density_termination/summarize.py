"""Summarize the first pass without fitting models before support is checked."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
w, o, l, r = (pd.read_parquet(TABLES/f"{name}.parquet")
              for name in ("window", "onset", "landmark", "recurrence"))

for name, data, strata in [
    ("onset_support", o, ["hours"]),
    ("landmark_support", l, ["minutes", "exposure"]),
    ("recurrence_support", r, []),
]:
    rows = []
    for cohort, df in [("Pooled", data), *data.groupby("cohort")]:
        groups = df.groupby(strata) if strata else [((), df)]
        for key, x in groups:
            d = x[x.status == "defined"]
            counts = d.groupby("patient").density.agg(["size", "min", "max"])
            row = dict(zip(strata, key))
            row.update(cohort=cohort, total=len(x), defined=len(d),
                       patients=len(counts), multi_run=int((d.runs >= 2).sum()),
                       below_099=int((d.density < .99).sum()),
                       patients_repeated=int((counts["size"] >= 2).sum()),
                       patients_range_ge_01=int((counts["max"]-counts["min"] >= .1).sum()))
            if name == "onset_support":
                row.update(terminations=int(d.terminated.sum()), censored=int((~d.terminated).sum()))
            if name == "landmark_support":
                t = d.terminated & (d.remaining <= 3600)
                p = d.remaining > 3600
                row.update(terminators=int(t.sum()), persisters=int(p.sum()),
                           indeterminate=int((~(t|p)).sum()),
                           median_terminator=d.loc[t,"density"].median(),
                           median_persister=d.loc[p,"density"].median())
            if name == "recurrence_support":
                row.update(observed_recurrence=int(d.recurred.sum()),
                           documented_sinus=int(d.sinus.sum()))
                for horizon in (30,60,360,1800,3600):
                    early = d.recurred & (d.followup <= horizon)
                    evaluable = early | (d.followup >= horizon)
                    row[f"recurrences_{horizon}"] = int(early.sum())
                    row[f"evaluable_{horizon}"] = int(evaluable.sum())
            rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES/f"{name}.csv",index=False)

pivot = w.pivot(index=["cohort","record","patient","start"],columns="hours",values="density")
rows=[]
for cohort, x in pivot.groupby(level="cohort"):
    for hours, longer in [(1,3),(3,6),(6,12),(12,24),(24,48)]:
        y=x[[hours,longer]].dropna() if longer in x else x.iloc[:0]
        if y.empty:
            continue
        delta=y[longer]-y[hours]
        rows.append(dict(cohort=cohort,short_h=hours,long_h=longer,
                         paired=len(y),median_absolute_change=np.median(abs(delta)),
                         spearman=y.corr(method="spearman").iloc[0,1]))
pd.DataFrame(rows).to_csv(TABLES/"density_window_sensitivity.csv",index=False)
