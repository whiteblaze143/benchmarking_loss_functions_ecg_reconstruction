"""Audit whether near-continuous histories drive the main six-hour contrast."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

tables=Path(__file__).resolve().parent/"tables"
data=pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'").copy()
data["density_01"]=data.density*10
data["log_runs"]=np.log1p(data.runs)
data["log_recency"]=np.log1p(data.recency_sec)
data["event"]=((data.duration<=3600) & data.terminated).astype(int)
rows=[]
for ceiling in (1,.99,.95):
    d=data[data.burden<=ceiling]
    evaluable=d[(d.event==1)|(d.duration>3600)]
    fit=smf.glm("event ~ density_01 + burden + log_runs + log_recency + C(cohort)",
                evaluable,family=Binomial()).fit(cov_type="cluster",
                         cov_kwds={"groups":evaluable.patient})
    lo,hi=fit.conf_int().loc["density_01"]
    rows.append(dict(burden_ceiling=ceiling,n_defined=len(d),n_evaluable=len(evaluable),
           patients=evaluable.patient.nunique(),events=int(evaluable.event.sum()),
           near_one=int(d.density.ge(.99).sum()),odds_ratio=np.exp(fit.params["density_01"]),
           ci_lo=np.exp(lo),ci_hi=np.exp(hi)))
pd.DataFrame(rows).to_csv(tables/"high_burden_one_hour_sensitivity.csv",index=False)
