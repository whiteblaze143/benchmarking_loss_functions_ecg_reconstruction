"""Check whether density overlaps with the longest-run fraction."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.outliers_influence import variance_inflation_factor

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'").copy()
d["burden_01"]=10*d.burden
d["density_01"]=10*d.density
d["longest_share_01"]=10*d.longest_share
d["log_runs"]=np.log1p(d.runs)
d["log_recency"]=np.log1p(d.recency_sec)
base=["burden_01","log_runs","log_recency"]
complete=base+["longest_share_01","density_01"]
x=np.column_stack([np.ones(len(d)),d[complete]])
pd.DataFrame(dict(term=complete,vif=[variance_inflation_factor(x,j)
     for j in range(1,len(complete)+1)])).to_csv(tables/"onset_predictor_collinearity.csv",index=False)
rows=[]
for model,terms in [("history",base),("history_longest",complete[:-1]),("history_longest_density",complete)]:
    fit=PHReg(d.duration,d[terms],status=d.terminated.astype(int),strata=d.cohort,ties="efron").fit(groups=d.patient)
    for term,estimate,interval in zip(terms,fit.params,fit.conf_int()):
        rows.append(dict(model=model,term=term,episodes=len(d),patients=d.patient.nunique(),
             hr=np.exp(estimate),ci_lo=np.exp(interval[0]),ci_hi=np.exp(interval[1]),
             partial_log_likelihood=fit.llf,partial_aic=-2*fit.llf+2*len(terms)))
pd.DataFrame(rows).to_csv(tables/"longest_run_model_sensitivity.csv",index=False)
