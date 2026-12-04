"""Fit initial matched-sample survival comparisons after checking support."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

root = Path(__file__).resolve().parent
tables = root/"tables"
data = pd.read_parquet(tables/"onset.parquet")
data["density_01"] = data.density*10
data["burden_01"] = data.burden*10
data["log_runs"] = np.log1p(data.runs)
data["log_recency"] = np.log1p(data.recency_sec)
all_predictors = ["density_01","burden_01","log_runs","log_recency"]
specs = {"M1":["burden_01"], "M2":["density_01"],
         "M3":["burden_01","density_01"],
         "M4":["burden_01","log_runs","log_recency"],
         "M5":["burden_01","log_runs","log_recency","density_01"]}
results=[]
for hours in (6,3,1,12):
    for sample,d in [("all_defined",data),("multi_run",data[data.runs>=2])]:
        g=d[d.hours==hours].dropna(subset=all_predictors)
        # Require variation in multiple patients and shared burden support.
        varying=g.loc[g.density<.99,"patient"].nunique()
        low=g.loc[g.density<.99,"burden"]
        high=g.loc[g.density>=.99,"burden"]
        overlap=not low.empty and not high.empty and min(low.max(),high.max())>max(low.min(),high.min())
        common=dict(hours=hours,sample=sample,episodes=len(g),patients=g.patient.nunique(),
                    events=int(g.terminated.sum()),patients_below_099=varying)
        if g.patient.nunique()<50 or g.terminated.sum()<50 or varying<20 or not overlap:
            results.append(dict(common,status="insufficient support"))
            continue
        # Evaluate the null partial likelihood with cohort-specific risk sets.
        # A zero linear predictor is fixed, so this model has zero coefficients.
        null=PHReg(g.duration,np.zeros((len(g),1)),status=g.terminated.astype(int),
                   strata=g.cohort,ties="efron")
        loglik=float(null.loglike(np.zeros(1)))
        results.append(dict(common,status="fit",model="M0",term="cohort_stratified_baseline",
                            loglik=loglik,aic=-2*loglik))
        for name, covs in specs.items():
            try:
                mod=PHReg(g.duration,g[covs],status=g.terminated.astype(int),
                          strata=g.cohort,ties="efron")
                fit=mod.fit(groups=g.patient)
                for i,c in enumerate(covs):
                    lo,hi=fit.conf_int()[i]
                    results.append(dict(common,status="fit",model=name,term=c,
                        hr=np.exp(fit.params[i]),ci_lo=np.exp(lo),ci_hi=np.exp(hi),
                        loglik=fit.llf,aic=-2*fit.llf+2*len(covs)))
            except (np.linalg.LinAlgError, ValueError) as exc:
                results.append(dict(common,status=str(exc),model=name))
pd.DataFrame(results).to_csv(tables/"termination_survival_models.csv",index=False)
