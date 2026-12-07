"""Spearman descriptions with patient-clustered bootstrap intervals."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"window.parquet").query("hours == 6 and status == 'defined'").copy()
d["offset_rate"]=3600*d.offsets/d.af_sec
d["sinus_rate"]=3600*d.sinus_offsets/d.af_sec
d["burden_band"]=pd.cut(d.burden,[0,.05,.2,.5,.8,.95,1])
rng=np.random.default_rng(553)


def spearman(x,y):
    a,b=rankdata(x),rankdata(y)
    a-=a.mean()
    b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return a@b/den if den else np.nan


rows=[]
for cohort,g in d.groupby("cohort"):
    for band,h in [("all",g),*g.groupby("burden_band",observed=True)]:
        for term in ("offset_rate","sinus_rate","longest_sec","median_sec","runs","gap_median_sec"):
            x=h.dropna(subset=[term]).reset_index(drop=True)
            ids=list(x.groupby("patient").indices.values())
            lo=hi=estimate=np.nan
            successful=0
            if len(ids)>=5:
                values=x[["density",term]].to_numpy()
                estimate=spearman(*values.T)
                if np.isfinite(estimate):
                    draws=[]
                    for _ in range(1000):
                        idx=np.concatenate([ids[j] for j in rng.integers(len(ids),size=len(ids))])
                        draws.append(spearman(*values[idx].T))
                    y=np.asarray(draws)
                    successful=int(np.isfinite(y).sum())
                    if successful>=900:
                        lo,hi=np.nanquantile(y,[.025,.975])
            rows.append(dict(cohort=cohort,burden_band=band,feature=term,
                   patients=len(ids),windows=len(x),spearman=estimate,
                   ci_lo=lo,ci_hi=hi,successful_bootstraps=successful))
pd.DataFrame(rows).to_csv(tables/"density_termination_correlations.csv",index=False)
