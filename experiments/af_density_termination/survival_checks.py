"""Check six-hour effects by cohort, within patients, and over episode duration."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.duration.hazard_regression import PHReg

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'").copy()
d["density_01"]=10*d.density
d["burden_01"]=10*d.burden
d["log_runs"]=np.log1p(d.runs)
d["log_recency"]=np.log1p(d.recency_sec)
d["mean_density_01"]=d.groupby("patient").density_01.transform("mean")
d["within_density_01"]=d.density_01-d.mean_density_01
history=["burden_01","log_runs","log_recency"]
rows=[]
for label,g,terms in [("within_between",d,history+["within_density_01","mean_density_01"]),
                      *[(c,g,history+["density_01"]) for c,g in d.groupby("cohort")]]:
    mod=PHReg(g.duration,g[terms],status=g.terminated.astype(int),
              strata=g.cohort,ties="efron")
    fit=mod.fit(groups=g.patient)
    residuals=fit.schoenfeld_residuals
    for i,t in enumerate(terms):
        lo,hi=fit.conf_int()[i]
        rho=spearmanr(g.duration,np.asarray(residuals)[:,i],nan_policy="omit").statistic
        rows.append(dict(analysis=label,episodes=len(g),patients=g.patient.nunique(),
              term=t,hr=np.exp(fit.params[i]),ci_lo=np.exp(lo),ci_hi=np.exp(hi),
              schoenfeld_time_rank_correlation=rho))
pd.DataFrame(rows).to_csv(tables/"primary_survival_checks.csv",index=False)

# Estimate separate effects in prespecified elapsed-duration intervals.
# Administrative truncation at the upper bound avoids using later events.
rows=[]
for lower,upper in [(0,360),(360,1800),(1800,3600),(3600,7200)]:
    g=d[d.duration>lower].copy()
    outcome=g.terminated & (g.duration<=upper)
    info=dict(start_sec=lower,end_sec=upper,episodes=len(g),patients=g.patient.nunique(),
              events=int(outcome.sum()),event_patients=g.loc[outcome,"patient"].nunique())
    if info["event_patients"]<20:
        rows.append(dict(info,status="limited support"))
        continue
    terms=history+["density_01"]
    model=PHReg(g.duration.clip(upper=upper),g[terms],status=outcome.astype(int),
                strata=g.cohort,entry=np.full(len(g),lower),ties="efron")
    fit=model.fit(groups=g.patient)
    lo,hi=fit.conf_int()[-1]
    rows.append(dict(info,status="fit",hr=np.exp(fit.params[-1]),
                     ci_lo=np.exp(lo),ci_hi=np.exp(hi)))
pd.DataFrame(rows).to_csv(tables/"density_effect_by_elapsed_duration.csv",index=False)
