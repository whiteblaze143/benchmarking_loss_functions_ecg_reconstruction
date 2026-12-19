"""Matched nested-window density Cox models using common episode sets."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
OUT=ROOT/"experiments/af_density_temporal_scale/results/multiscale_associations.csv"
WINDOWS=[60,360,720,1440,2880]
PAIRS=[(60,360),(180,1440),(360,2880)]


def hour_label(minutes):
    return f"{int(minutes//60)}h" if minutes%60==0 else f"{minutes/60:g}h"


def load(w,coverage):
    return pd.read_parquet(PRIVATE/f"riskset_W{w}_L6_H60_{coverage}.parquet").set_index("episode_id",drop=False)


def fit(data,features,coverage,scope):
    data=data.copy()
    rem=np.maximum(pd.to_numeric(data.remaining_sec,errors="coerce"),1e-3)
    data["T"]=np.minimum(rem,3600.0)
    data["E"]=(pd.to_numeric(data.terminated,errors="coerce").fillna(0).astype(int).eq(1)&(rem<=3600.0)).astype(int)
    cols=features+["T","E","patient_id","cohort"]
    x=data[cols].replace([np.inf,-np.inf],np.nan).dropna()
    row={"coverage":coverage,"scope":scope,"n_episodes":len(x),"n_patients":x.patient_id.nunique(),"n_events":int(x.E.sum()),"model":"+".join(features),"status":"unsupported"}
    if len(x)<30 or x.patient_id.nunique()<8 or x.E.sum()<10 or any(x[f].std()<1e-9 for f in features):return row
    try:
        cph=CoxPHFitter(penalizer=1e-4)
        cph.fit(x,duration_col="T",event_col="E",strata=["cohort"],cluster_col="patient_id",robust=True)
        row["status"]="fit"
        for f in features:
            b=float(cph.params_[f]);se=float(cph.summary.loc[f,"se(coef)"])
            row.update({f"hr_{f}":float(np.exp(b)),f"lo_{f}":float(np.exp(b-1.96*se)),f"hi_{f}":float(np.exp(b+1.96*se)),f"p_{f}":float(cph.summary.loc[f,"p"])})
    except Exception as e:row.update({"status":"failed","error":type(e).__name__})
    return row


def main():
    rows=[]
    for coverage in ["strict100","coverage95"]:
        cache={w:load(w,coverage) for w in set(WINDOWS+[x for pair in PAIRS for x in pair])}
        # Pairwise matched estimates: both densities defined and same episodes in both terms.
        for wa,wb in PAIRS:
            da,db=cache[wa],cache[wb]
            ids=set(da.index)&set(db.index)
            ids={i for i in ids if pd.notna(da.loc[i,"w6h_density"]) and pd.notna(db.loc[i,"w6h_density"])}
            x=da.loc[sorted(ids)].copy()
            fa,fb=f"density_{hour_label(wa)}",f"density_{hour_label(wb)}"
            x[fa]=10*pd.to_numeric(x.w6h_density,errors="coerce")
            x[fb]=10*pd.to_numeric(db.loc[x.index,"w6h_density"],errors="coerce")
            x["density_long_minus_short"]=x[fb]-x[fa]
            x["burden10"]=10*pd.to_numeric(x.w6h_burden_full_window,errors="coerce")
            for feats in [["burden10",fa],["burden10",fb],["burden10",fa,fb],["burden10","density_long_minus_short"]]:
                rows.append({"W_pair":f"{wa}-{wb}",**fit(x,feats,coverage,"pairwise_common_episodes")})
        # Five-scale model; all five density estimates are defined on the same index episodes.
        frames=[cache[w] for w in WINDOWS]
        ids=set.intersection(*(set(d.index) for d in frames))
        ids={i for i in ids if all(pd.notna(frames[j].loc[i,"w6h_density"]) for j in range(len(WINDOWS)))}
        x=frames[0].loc[sorted(ids)].copy()
        feats=[f"density_{hour_label(w)}" for w in WINDOWS]
        for w,f in zip(WINDOWS,feats):x[f]=10*pd.to_numeric(frames[WINDOWS.index(w)].loc[x.index,"w6h_density"],errors="coerce")
        x["burden10"]=10*pd.to_numeric(x.w6h_burden_full_window,errors="coerce")
        rows.append({"W_pair":"1-6-12-24-48",**fit(x,["burden10"]+feats,coverage,"all_scales_common_episodes")})
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(pd.DataFrame(rows)[[c for c in ["W_pair","coverage","scope","n_episodes","n_patients","n_events","model","status"] if c in pd.DataFrame(rows)]].to_string(index=False))


if __name__=="__main__":main()
