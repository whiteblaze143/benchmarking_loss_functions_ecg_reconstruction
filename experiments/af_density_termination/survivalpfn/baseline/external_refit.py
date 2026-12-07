"""Paired one-hour external bootstrap including training and censoring refits."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from external_validation import d, evaluate, weight_outcomes

tables=Path(__file__).resolve().parent/"tables"
rng=np.random.default_rng(491)
horizon=3600
longest="--longest" in sys.argv
blocks={key:[g for _,g in group.groupby("patient")] for key,group in d.groupby("cohort")}


def draw(cohorts):
    return pd.concat([blocks[key][i] for key in cohorts
                      for i in rng.integers(len(blocks[key]),size=len(blocks[key]))],
                     ignore_index=True)


def design(x):
    terms=["burden","log_runs","log_recency"]
    if longest:
        terms.append("longest_share")
    return np.column_stack([np.ones(len(x)),x[terms+["density"]]])


def delta(train,test):
    train=weight_outcomes(train,horizon)
    test=weight_outcomes(test,horizon)
    x,z=design(train),design(test)
    predictions=[]
    for k in (x.shape[1]-1,x.shape[1]):
        fit=sm.GLM(train.event,x[:,:k],family=sm.families.Binomial(),
                   freq_weights=train.weight).fit(maxiter=50)
        if not fit.converged:
            return np.full(2,np.nan)
        predictions.append(evaluate(test.event.to_numpy(),fit.predict(z[:,:k]),test.weight.to_numpy())[:2])
    return np.asarray(predictions[1])-predictions[0]


rows=[]
for held in blocks:
    training=[x for x in blocks if x!=held]
    point=delta(d[d.cohort.isin(training)],d[d.cohort==held])
    changes=[]
    for _ in range(1000):
        try:
            changes.append(delta(draw(training),draw([held])))
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            changes.append(np.full(2,np.nan))
    for j,name in enumerate(("auc","brier")):
        x=np.asarray(changes)[:,j]
        valid=x[np.isfinite(x)]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=900 else [np.nan,np.nan]
        rows.append(dict(cohort=held,horizon_sec=horizon,metric=name,difference=point[j],
                         ci_lo=lo,ci_hi=hi,valid_draws=len(valid),total_draws=1000))
output="external_refit_longest_one_hour.csv" if longest else "external_refit_bootstrap_one_hour.csv"
pd.DataFrame(rows).to_csv(tables/output,index=False)
