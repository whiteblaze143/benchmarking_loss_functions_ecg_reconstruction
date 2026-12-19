"""Evaluate locked M03/M17 history and history-plus-density arms across W/L/H."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
sys.path.insert(0, str(EXT / "scripts"))
from common_survival import LOCKED_ARMS, fit_model_state, predict_model_state
sys.path.insert(0, str(ROOT / "experiments/af_termination_four_cohort_audit_v2/scripts"))
from importlib import import_module
_corrected=import_module("01_ipcw_audit_and_reeval")
compute_ipcw_weights=_corrected.corrected_ipcw_B_numpy

PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
RES = ROOT / "experiments/af_density_temporal_scale/results"
MODELS = ["M03_RegDiscreteLogit", "M17_LogisticHazard"]
ARMS = ["A5_ConvHistory_Pers", "A6_Pers_Density"]


def score(y, w, p):
    if not np.isfinite(p).all(): return np.nan,np.nan
    auc,brier,_=_corrected.fast_weighted_auroc_and_briers(y,w,p)
    return auc,brier


def patient_bootstrap_delta(t, event, horizon, p0, p1, groups, n_boot=500):
    ids = np.unique(groups)
    rows = [np.flatnonzero(groups == x) for x in ids]
    rng = np.random.default_rng(20261218)
    deltas=[]
    for _ in range(n_boot):
        idx=np.concatenate([rows[j] for j in rng.integers(0,len(rows),len(rows))])
        _,y,w=compute_ipcw_weights(t[idx],event[idx],horizon)
        a,_=score(y,w,p0[idx]); b,_=score(y,w,p1[idx])
        if np.isfinite(a) and np.isfinite(b): deltas.append(b-a)
    if len(deltas)<100: return np.nan,np.nan,len(deltas)
    return float(np.quantile(deltas,.025)),float(np.quantile(deltas,.975)),len(deltas)


def patient_bootstrap_brier_delta(t,event,horizon,p0,p1,groups,n_boot=500):
    ids=np.unique(groups);rows=[np.flatnonzero(groups==x) for x in ids]
    rng=np.random.default_rng(20261218);deltas=[]
    for _ in range(n_boot):
        idx=np.concatenate([rows[j] for j in rng.integers(0,len(rows),len(rows))])
        _,y,w=compute_ipcw_weights(t[idx],event[idx],horizon)
        _,b0=score(y,w,p0[idx]);_,b1=score(y,w,p1[idx])
        if np.isfinite(b0) and np.isfinite(b1):deltas.append(b1-b0)
    if len(deltas)<100:return np.nan,np.nan,len(deltas)
    return float(np.quantile(deltas,.025)),float(np.quantile(deltas,.975)),len(deltas)


def folds(df, horizon):
    cohorts=sorted(df.cohort.unique())
    if len(cohorts)>1:
        for c in cohorts:
            te=np.flatnonzero(df.cohort.to_numpy()==c)
            tr=np.flatnonzero(df.cohort.to_numpy()!=c)
            if len(tr) and len(te): yield tr,te,"LOCO"
    else:
        n=min(5,df.patient_id.nunique())
        if n<2: return
        groups=df.patient_id.to_numpy()
        yield from ((tr,te,"patient_grouped_cv") for tr,te in GroupKFold(n_splits=n).split(df,groups=groups))


def run_file(path):
    p=path.stem.replace("riskset_W","").split("_")
    w,l,h=map(int,[p[0],p[1][1:],p[2][1:]])
    coverage=p[-1]
    d=pd.read_parquet(path).reset_index(drop=True)
    n_all=len(d)
    d=d[pd.to_numeric(d.w6h_density,errors="coerce").notna()].reset_index(drop=True)
    if w==15:
        return [{"W_min":w,"L_min":l,"H_min":h,"coverage":coverage,"status":"measurement_only","n_eligible_all":n_all,"n_episodes":len(d),"n_patients":d.patient_id.nunique()}]
    if len(d)<20 or d.patient_id.nunique()<5:
        return [{"W_min":w,"L_min":l,"H_min":h,"coverage":coverage,"status":"unsupported","n_eligible_all":n_all,"n_episodes":len(d),"n_patients":d.patient_id.nunique()}]
    d["T"]=np.maximum(pd.to_numeric(d.remaining_sec,errors="coerce").to_numpy(float),1e-3)
    d["E"]=pd.to_numeric(d.terminated,errors="coerce").fillna(0).astype(int)
    d["w6h_density_fill"]=pd.to_numeric(d.w6h_density,errors="coerce")
    horizon=h*60.0
    _,y,ipcw=compute_ipcw_weights(d["T"].to_numpy(),d["E"].to_numpy(),horizon)
    result=[]; oof={}
    for model in MODELS:
        for arm in ARMS:
            cols=LOCKED_ARMS[arm]
            pred=np.full(len(d),np.nan)
            fold_modes=[]
            for tr_i,te_i,mode in folds(d,horizon):
                tr=d.iloc[tr_i].reset_index(drop=True); te=d.iloc[te_i].reset_index(drop=True)
                state=fit_model_state(model,tr,cols,seed=2026,device="cpu",horizon=horizon)
                pred[te_i],_=predict_model_state(state,te)
                fold_modes.append(mode)
            oof[(model,arm)]=pred
            auc,brier=score(y,ipcw,pred)
            cohort_scores={}
            for cohort in sorted(d.cohort.unique()):
                m=d.cohort.to_numpy()==cohort
                _,yc,wc=compute_ipcw_weights(d.loc[m,"T"].to_numpy(),d.loc[m,"E"].to_numpy(),horizon)
                ac,bc=score(yc,wc,pred[m]); cohort_scores[f"auroc_{cohort}"]=ac; cohort_scores[f"brier_{cohort}"]=bc
            requested=['IRIDIA','LTAFDB','SHDB','ZENODO']
            cohort_auc=[cohort_scores.get(f'auroc_{c}',np.nan) for c in requested]
            macro_auc=float(np.mean(cohort_auc)) if np.isfinite(cohort_auc).all() else np.nan
            counts=d.groupby('patient_id').patient_id.transform('size').to_numpy(float)
            patient_auc,_=score(y,ipcw/counts,pred)
            cal=_corrected.eval_cal(y,ipcw,pred) if np.isfinite(pred).all() else {}
            result.append({"W_min":w,"L_min":l,"H_min":h,"coverage":coverage,"model":model,"arm":arm,
                "validation":"+".join(sorted(set(fold_modes))),"n_eligible_all":n_all,"n_episodes":len(d),"n_patients":d.patient_id.nunique(),
                "n_events_H":int(((d["E"]==1)&(d["T"]<=horizon)).sum()),"n_censored_before_H":int(((d["E"]==0)&(d["T"]<horizon)).sum()),
                "status":"fit" if np.isfinite(auc) else "unsupported_auc","auroc_ipcw":auc,"brier_ipcw":brier,
                "macro_auroc_four_cohorts":macro_auc,"patient_weighted_auroc":patient_auc,
                "calibration_intercept":cal.get('cal_logit_int',np.nan),"calibration_slope":cal.get('cal_slope',np.nan),**cohort_scores})
    # Paired patient bootstrap compares density to the matched conventional-history arm.
    for model in MODELS:
        p0=oof[(model,ARMS[0])]; p1=oof[(model,ARMS[1])]
        lo,hi,n=patient_bootstrap_delta(d["T"].to_numpy(),d["E"].to_numpy(),horizon,p0,p1,d.patient_id.to_numpy())
        delta=score(y,ipcw,p1)[0]-score(y,ipcw,p0)[0]
        blo,bhi,bn=patient_bootstrap_brier_delta(d["T"].to_numpy(),d["E"].to_numpy(),horizon,p0,p1,d.patient_id.to_numpy())
        bdelta=score(y,ipcw,p1)[1]-score(y,ipcw,p0)[1]
        for row in result:
            if row["model"]==model and row["arm"]==ARMS[1]:
                row.update({"delta_auc_A6_minus_A5":delta,"delta_auc_ci_lo":lo,"delta_auc_ci_hi":hi,"delta_boot_valid":n,
                            "delta_brier_A6_minus_A5":bdelta,"delta_brier_ci_lo":blo,"delta_brier_ci_hi":bhi,"delta_brier_boot_valid":bn})
    return result


def main():
    files=sorted(PRIVATE.glob("riskset_W*_strict100.parquet"))+sorted(PRIVATE.glob("riskset_W*_coverage95.parquet"))
    rows=[]
    for i,f in enumerate(files,1):
        print(f"[{i}/{len(files)}] {f.name}",flush=True)
        try: rows.extend(run_file(f))
        except Exception as exc:
            p=f.stem.replace("riskset_W","").split("_")
            raw=pd.read_parquet(f);eligible=raw[raw.w6h_density.notna()]
            rows.append({"W_min":int(p[0]),"L_min":int(p[1][1:]),"H_min":int(p[2][1:]),"coverage":p[-1],"status":"failed","error":type(exc).__name__,
                         "n_eligible_all":len(raw),"n_episodes":len(eligible),"n_patients":eligible.patient_id.nunique(),
                         "n_events_H":int(((eligible.terminated==1)&(eligible.remaining_sec<=int(p[2][1:])*60)).sum())})
        pd.DataFrame(rows).to_csv(RES/"timeframe_prediction_m03_m17.csv",index=False)


if __name__=="__main__": main()
