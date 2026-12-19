"""Fit pooled cohort-stratified within/between patient historical AF models."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

PRIVATE=Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"experiments/af_density_temporal_scale/results/within_between_timeframe.csv"


def main():
    rows=[]
    files=sorted(PRIVATE.glob("riskset_W*_strict100.parquet"))+sorted(PRIVATE.glob("riskset_W*_coverage95.parquet"))
    for f in files:
        p=f.stem.replace("riskset_W","").split("_")
        w,l,h=map(int,[p[0],p[1][1:],p[2][1:]])
        cov=p[-1]
        d=pd.read_parquet(f)
        d=d.copy()
        rem=np.maximum(pd.to_numeric(d.remaining_sec,errors="coerce"),1e-3)
        d["T"]=np.minimum(rem,h*60.0)
        d["E"]=(pd.to_numeric(d.terminated,errors="coerce").fillna(0).astype(int).eq(1)&(rem<=h*60.0)).astype(int)
        d["burden"]=10*pd.to_numeric(d.w6h_burden_full_window,errors="coerce")
        d["density"]=10*pd.to_numeric(d.w6h_density,errors="coerce")
        for col in ["burden","density"]:
            d[f"{col}_mean"]=d.groupby("patient_id")[col].transform("mean")
            d[f"{col}_within"]=d[col]-d[f"{col}_mean"]
        for kind,cols,base in [("burden",["burden_within","burden_mean"],d),
                               ("density",["density_within","density_mean"],d[d.density.notna()]),
                               ("burden_density",["burden_within","burden_mean","density_within","density_mean"],d[d.density.notna()])]:
            base=base.copy()
            for raw in (["burden","density"] if kind=="burden_density" else [kind]):
                base[f"{raw}_mean"]=base.groupby("patient_id")[raw].transform("mean")
                base[f"{raw}_within"]=base[raw]-base[f"{raw}_mean"]
            x=base[cols+["T","E","patient_id","cohort"]].replace([np.inf,-np.inf],np.nan).dropna()
            out={"W_min":w,"L_min":l,"H_min":h,"coverage":cov,"model":kind,"n_fit":len(x),
                 "n_patients":x.patient_id.nunique(),"n_events":int(x.E.sum()),"status":"unsupported"}
            if w==15:
                out['status']='measurement_only'
            elif len(x)>=30 and x.patient_id.nunique()>=8 and x.E.sum()>=10 and all(x[c].std()>1e-9 for c in cols):
                try:
                    cph=CoxPHFitter(penalizer=1e-4)
                    cph.fit(x,duration_col="T",event_col="E",strata=["cohort"],cluster_col="patient_id",robust=True)
                    out["status"]="fit"
                    for c in cols:
                        b=float(cph.params_[c]);se=float(cph.summary.loc[c,"se(coef)"])
                        out.update({f"hr_{c}":float(np.exp(b)),f"lo_{c}":float(np.exp(b-1.96*se)),f"hi_{c}":float(np.exp(b+1.96*se)),f"p_{c}":float(cph.summary.loc[c,"p"])})
                except Exception as e: out.update({"status":"failed","error":type(e).__name__})
            rows.append(out)
        pd.DataFrame(rows).to_csv(OUT,index=False)
        print(f.stem,flush=True)


if __name__=="__main__":main()
