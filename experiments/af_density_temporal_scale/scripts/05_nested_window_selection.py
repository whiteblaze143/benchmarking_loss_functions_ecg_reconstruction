"""Nested patient-grouped selection of historical window using training folds only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[3]
EXT=ROOT/"experiments/af_termination_four_cohort_extension"
sys.path.insert(0,str(EXT/"scripts"))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(ROOT/"experiments/af_termination_four_cohort_audit_v2/scripts"))
from importlib import import_module
_corrected=import_module("01_ipcw_audit_and_reeval")

PRIVATE=Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
OUT=ROOT/"experiments/af_density_temporal_scale/results/nested_window_selection.csv"
WINDOWS=[60,120,180,360,720]
MODELS=["M03_RegDiscreteLogit","M17_LogisticHazard"]
COLS=LOCKED_ARMS["A5_ConvHistory_Pers"]


def score(d,p,h=3600):
    if not np.isfinite(p).all(): return np.nan,np.nan
    t=np.maximum(d.remaining_sec.to_numpy(float),1e-3); ev=d.terminated.to_numpy(int)
    _,y,w=_corrected.corrected_ipcw_B_numpy(t,ev,h)
    auc,brier,_=_corrected.fast_weighted_auroc_and_briers(y,w,p)
    return auc,brier


def main():
    by_w={}
    for w in WINDOWS:
        d=pd.read_parquet(PRIVATE/f"riskset_W{w}_L6_H60_strict100.parquet").copy()
        by_w[w]=d.set_index("episode_id",drop=False)
    ids=set.intersection(*(set(x.index) for x in by_w.values()))
    ids=sorted(ids)
    base=by_w[WINDOWS[0]].loc[ids].reset_index(drop=True)
    groups=base.patient_id.to_numpy()
    n_outer=min(5,len(np.unique(groups)))
    outer=GroupKFold(n_splits=n_outer)
    out_rows=[]; selection=[]
    for model in MODELS:
        selected_oof=np.full(len(base),np.nan); fixed_oof=np.full(len(base),np.nan)
        for fold,(tr_i,te_i) in enumerate(outer.split(base,groups=groups),1):
            tr_ids=set(base.iloc[tr_i].episode_id); te_ids=set(base.iloc[te_i].episode_id)
            inner_groups=base.iloc[tr_i].patient_id.to_numpy()
            inner=GroupKFold(n_splits=min(3,len(np.unique(inner_groups))))
            vals={w:[] for w in WINDOWS}
            for in_tr,in_va in inner.split(base.iloc[tr_i],groups=inner_groups):
                tr_ep=set(base.iloc[tr_i].iloc[in_tr].episode_id); va_ep=set(base.iloc[tr_i].iloc[in_va].episode_id)
                for w in WINDOWS:
                    dw=by_w[w]
                    tr=dw.loc[dw.index.intersection(tr_ep)].reset_index(drop=True)
                    va=dw.loc[dw.index.intersection(va_ep)].reset_index(drop=True)
                    st=fit_model_state(model,tr,COLS,seed=2026,device="cpu",horizon=3600)
                    p,_=predict_model_state(st,va)
                    auc,_=score(va,p)
                    if np.isfinite(auc): vals[w].append(auc)
            means={w:(float(np.mean(v)) if v else -np.inf) for w,v in vals.items()}
            best=max(WINDOWS,key=lambda w:(means[w],-w))
            selection.append({"model":model,"outer_fold":fold,"selected_W_min":best,"outer_train_patients":len(np.unique(inner_groups)),
                              "inner_auc_by_W":";".join(f"{w}:{means[w]:.6f}" for w in WINDOWS)})
            for dest,w in [(selected_oof,best),(fixed_oof,360)]:
                dw=by_w[w]
                tr=dw.loc[dw.index.intersection(tr_ids)].reset_index(drop=True)
                te=dw.loc[dw.index.intersection(te_ids)].reset_index(drop=True)
                st=fit_model_state(model,tr,COLS,seed=2026,device="cpu",horizon=3600)
                p,_=predict_model_state(st,te)
                lookup={x:i for i,x in enumerate(base.episode_id)}
                dest[[lookup[x] for x in te.episode_id]]=p
        auc,brier=score(base,selected_oof)
        auc6,brier6=score(base,fixed_oof)
        out_rows.append({"model":model,"selection":"nested_patient_grouped_5x3","n_episodes":len(base),"n_patients":len(np.unique(groups)),
            "selected_window_auroc_ipcw":auc,"selected_window_brier_ipcw":brier,"fixed_6h_auroc_ipcw":auc6,
            "fixed_6h_brier_ipcw":brier6,"delta_auc_selected_minus_6h":auc-auc6,
            "selected_nonfinite_predictions":int((~np.isfinite(selected_oof)).sum()),"fixed_6h_nonfinite_predictions":int((~np.isfinite(fixed_oof)).sum()),
            "selected_window_counts":";".join(f"{w}:{sum(r['model']==model and r['selected_W_min']==w for r in selection)}" for w in WINDOWS)})
    pd.DataFrame(out_rows).to_csv(OUT,index=False)
    pd.DataFrame(selection).to_csv(OUT.with_name("nested_window_selection_folds.csv"),index=False)
    print(pd.DataFrame(out_rows).to_string(index=False))


if __name__=="__main__":main()
