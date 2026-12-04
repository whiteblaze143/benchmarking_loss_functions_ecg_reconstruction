"""Patient-held-out comparison at one hour using common evaluable episodes."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'").copy()
d["event"]=(d.terminated & (d.duration<=3600)).astype(int)
d=d[(d.event==1)|(d.duration>3600)].copy()
d["log_runs"]=np.log1p(d.runs)
d["log_recency"]=np.log1p(d.recency_sec)
rng=np.random.default_rng(388)
folds={}
for _,g in d.groupby("cohort"):
    patients=rng.permutation(g.patient.unique())
    folds.update(zip(patients,np.arange(len(patients))%5))
d["fold"]=d.patient.map(folds)
spec={"burden":"burden","density":"density","burden_density":"burden+density",
      "history":"burden+log_runs+log_recency",
      "history_density":"burden+log_runs+log_recency+density"}
for name,terms in spec.items():
    d["risk_"+name]=np.nan
    for fold in range(5):
        train=d[d.fold!=fold]
        test=d[d.fold==fold]
        assert not set(train.patient)&set(test.patient)
        fitted=smf.glm(f"event ~ C(cohort) + {terms}",train,family=Binomial()).fit()
        d.loc[test.index,"risk_"+name]=fitted.predict(test)
    assert d["risk_"+name].notna().all()

def scores(g,name):
    y=g.event.to_numpy()
    p=g["risk_"+name].to_numpy()
    n1=y.sum()
    n0=len(y)-n1
    auc=(rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan
    return np.array([auc,np.mean((p-y)**2)])

rows=[]
comparisons={"burden_density":"burden","history_density":"history"}
for label,g in [("Pooled",d),*d.groupby("cohort")]:
    blocks={c:[x for _,x in z.groupby("patient")] for c,z in g.groupby("cohort")}
    boot={name:[] for name in comparisons}
    for _ in range(1000):
        draw=pd.concat([b[j] for b in blocks.values() for j in rng.integers(len(b),size=len(b))])
        for name,parent in comparisons.items():
            boot[name].append(scores(draw,name)-scores(draw,parent))
    for name in spec:
        auc,brier=scores(g,name)
        row=dict(cohort=label,model=name,episodes=len(g),patients=g.patient.nunique(),
                 auc=auc,brier=brier)
        if name in comparisons:
            delta=scores(g,name)-scores(g,comparisons[name])
            ci=np.nanquantile(boot[name],[.025,.975],axis=0)
            row.update(delta_auc=delta[0],delta_auc_lo=ci[0,0],delta_auc_hi=ci[1,0],
                       delta_brier=delta[1],delta_brier_lo=ci[0,1],delta_brier_hi=ci[1,1])
        rows.append(row)
pd.DataFrame(rows).to_csv(tables/"patient_grouped_validation.csv",index=False)
