"""Summarize comparable partial likelihoods on the same episode samples."""
from pathlib import Path

import pandas as pd

tables=Path(__file__).resolve().parent/"tables"
x=pd.read_csv(tables/"termination_survival_models.csv").query("status=='fit'")
fit=x[["hours","sample","model","episodes","patients","events","loglik","aic"]].drop_duplicates()
rows=[]
for (hours,sample),g in fit.groupby(["hours","sample"]):
    m=g.set_index("model")
    for base,augmented in [("M0","M1"),("M0","M2"),("M1","M3"),("M0","M4"),("M4","M5")]:
        if not {base,augmented}.issubset(m.index):
            continue
        a,b=m.loc[base],m.loc[augmented]
        assert (a[["episodes","patients","events"]]==b[["episodes","patients","events"]]).all()
        assert b.loglik>=a.loglik-1e-5
        rows.append(dict(hours=hours,sample=sample,baseline=base,augmented=augmented,
               episodes=int(a.episodes),patients=int(a.patients),events=int(a.events),
               partial_log_likelihood_gain=b.loglik-a.loglik,
               partial_aic_change=b.aic-a.aic))
pd.DataFrame(rows).to_csv(tables/"onset_nested_model_comparison.csv",index=False)
