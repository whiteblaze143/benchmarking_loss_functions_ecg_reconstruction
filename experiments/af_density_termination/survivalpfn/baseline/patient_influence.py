"""Quantify episode concentration and refit after prespecified exclusions."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

tables = Path(__file__).resolve().parent / "tables"
d = pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'").copy()
d["density_01"] = 10*d.density
d["burden_01"] = 10*d.burden
d["log_runs"] = np.log1p(d.runs)
d["log_recency"] = np.log1p(d.recency_sec)
excluded = set()
rows = []
for cohort,g in d.groupby("cohort"):
    counts=g.groupby("patient").size().sort_values(ascending=False)
    cutoff=counts.iloc[int(np.ceil(.05*len(counts)))-1]
    high=counts[counts>=cutoff]
    excluded.update(high.index)
    means=g.groupby("patient").density.mean()
    rows.append(dict(cohort=cohort,episodes=len(g),patients=len(counts),
        effective_patients_by_episode_weight=len(g)**2/(counts**2).sum(),
        high_contributing_patients=len(high),high_contributing_episodes=int(high.sum()),
        threshold_episodes=int(cutoff),mean_density_episode_weighted=g.density.mean(),
        mean_density_patient_weighted=means.mean()))
pd.DataFrame(rows).to_csv(tables/"onset_patient_concentration.csv",index=False)
subsets=[("all",d),("exclude_high_contributors",d[~d.patient.isin(excluded)])]
subsets += [(f"exclude_{c}",d[d.cohort!=c]) for c in sorted(d.cohort.unique())]
rows=[]
for label,g in subsets:
    x=g[["burden_01","log_runs","log_recency","density_01"]]
    fit=PHReg(g.duration,x,status=g.terminated.astype(int),strata=g.cohort,ties="efron").fit(groups=g.patient)
    lo,hi=fit.conf_int()[-1]
    rows.append(dict(analysis=label,episodes=len(g),patients=g.patient.nunique(),
                     offsets=int(g.terminated.sum()),hr=np.exp(fit.params[-1]),
                     ci_lo=np.exp(lo),ci_hi=np.exp(hi)))
pd.DataFrame(rows).to_csv(tables/"onset_patient_influence.csv",index=False)
