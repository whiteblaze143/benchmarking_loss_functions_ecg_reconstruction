"""Estimate exploratory fixed-horizon associations in evaluable outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

root=Path(__file__).resolve().parent
tables=root/"tables"
landmark=pd.read_parquet(tables/"landmark.parquet").query("minutes==30")
recurrence=pd.read_parquet(tables/"recurrence.parquet")
analyses=[]
for exposure,x in landmark.groupby("exposure"):
    event=x.terminated & (x.remaining<=3600)
    evaluable=event | (x.remaining>3600)
    analyses.append((f"termination_next_hour_{exposure}",x.loc[evaluable].assign(event=event)))
for label,x in [("all_annotations",recurrence),("documented_sinus",recurrence[recurrence.sinus])]:
    event=x.recurred & (x.followup<=360)
    evaluable=event | (x.followup>=360)
    analyses.append((f"recurrence_next_six_minutes_{label}",x.loc[evaluable].assign(event=event)))

rows=[]
for label,x in analyses:
    d=x[x.status=="defined"].copy()
    d["event"]=d.event.astype(int)
    d["density_01"]=10*d.density
    d["burden_01"]=10*d.burden
    d["log_runs"]=np.log1p(d.runs)
    d["log_dur"]=np.log(d.duration)
    d["log_recency"]=np.log1p(d.recency_sec)
    covs="burden_01 + log_runs + C(cohort)"
    if label.startswith("recurrence"):
        covs += " + log_dur"
    elif label.endswith("pre_onset"):
        covs += " + log_recency"
    for adjustment,formula in [("density_only","density_01 + C(cohort)"),
                               ("adjusted",f"density_01 + {covs}")]:
        fit=smf.glm("event ~ "+formula,data=d,family=Binomial()).fit(
             cov_type="cluster",cov_kwds={"groups":d.patient})
        lo,hi=fit.conf_int().loc["density_01"]
        rows.append(dict(analysis=label,adjustment=adjustment,patients=d.patient.nunique(),
             episodes=len(d),events=d.event.sum(),odds_ratio=np.exp(fit.params["density_01"]),
             ci_lo=np.exp(lo),ci_hi=np.exp(hi)))
pd.DataFrame(rows).to_csv(tables/"fixed_horizon_models.csv",index=False)
