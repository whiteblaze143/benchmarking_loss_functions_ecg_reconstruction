"""Fit descriptive same-window rates conditional on burden and cohort."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Poisson

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"window.parquet").query("hours == 6 and status == 'defined'").copy()
d["density_01"]=10*d.density
d["burden_01"]=10*d.burden
rows=[]
for endpoint,g in [("offsets",d),("sinus_offsets",d[d.cohort!="IRIDIA"])]:
    subsets=[("Pooled",g),*g.groupby("cohort")]
    for cohort,x in subsets:
        counts=int(x[endpoint].sum())
        info=dict(endpoint=endpoint,cohort=cohort,windows=len(x),
                  patients=x.patient.nunique(),events=counts,af_hours=x.af_sec.sum()/3600)
        if info["patients"]<30 or counts<50:
            rows.append(dict(info,status="insufficient support"))
            continue
        formula=f"{endpoint} ~ density_01 + burden_01"
        if cohort=="Pooled":
            formula+=" + C(cohort)"
        fit=smf.glm(formula,x,offset=np.log(x.af_sec/3600),family=Poisson()).fit(
              cov_type="cluster",cov_kwds={"groups":x.patient})
        lo,hi=fit.conf_int().loc["density_01"]
        rows.append(dict(info,status="descriptive",rate_ratio=np.exp(fit.params.density_01),
                   ci_lo=np.exp(lo),ci_hi=np.exp(hi),pearson_dispersion=fit.pearson_chi2/fit.df_resid))
pd.DataFrame(rows).to_csv(tables/"density_termination_count_models.csv",index=False)
