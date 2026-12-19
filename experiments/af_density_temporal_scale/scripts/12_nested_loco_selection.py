"""Select W inside patient-grouped training folds and evaluate each held-out cohort."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
from importlib import import_module
metric=import_module('01_ipcw_audit_and_reeval')

WINDOWS=[60,120,180,360,720]
MODELS=['M03_RegDiscreteLogit','M17_LogisticHazard']
COHORTS=['IRIDIA','LTAFDB','SHDB','ZENODO']
COLS=LOCKED_ARMS['A5_ConvHistory_Pers']
OUT=ROOT/'experiments/af_density_temporal_scale/results/nested_loco_selection.csv'


def score(d,p):
    _,y,w=metric.corrected_ipcw_B_numpy(d.remaining_sec.to_numpy(float),d.terminated.to_numpy(int),3600)
    auc,brier,_=metric.fast_weighted_auroc_and_briers(y,w,p)
    return auc,brier


def main():
    by_w={w:pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_strict100.parquet').set_index('episode_id',drop=False) for w in WINDOWS}
    ids=sorted(set.intersection(*(set(x.index) for x in by_w.values())))
    base=by_w[60].loc[ids].reset_index(drop=True)
    rows=[]
    for model in MODELS:
        oof_sel=np.full(len(base),np.nan);oof_fix=np.full(len(base),np.nan)
        for cohort in COHORTS:
            outer_train=np.flatnonzero(base.cohort.to_numpy()!=cohort)
            outer_test=np.flatnonzero(base.cohort.to_numpy()==cohort)
            groups=base.iloc[outer_train].patient_id.to_numpy()
            splitter=GroupKFold(n_splits=3)
            vals={w:[] for w in WINDOWS}
            for inner_tr,inner_va in splitter.split(base.iloc[outer_train],groups=groups):
                tr_ids=base.iloc[outer_train[inner_tr]].episode_id.tolist()
                va_ids=base.iloc[outer_train[inner_va]].episode_id.tolist()
                for w in WINDOWS:
                    tr=by_w[w].loc[tr_ids].reset_index(drop=True);va=by_w[w].loc[va_ids].reset_index(drop=True)
                    state=fit_model_state(model,tr,COLS,seed=2026,device='cpu',horizon=3600)
                    p,_=predict_model_state(state,va);auc,_=score(va,p)
                    if np.isfinite(auc):vals[w].append(auc)
            means={w:(np.mean(x) if len(x)==3 else -np.inf) for w,x in vals.items()}
            best=max(WINDOWS,key=lambda w:(means[w],-w))
            tr_ids=base.iloc[outer_train].episode_id.tolist();te_ids=base.iloc[outer_test].episode_id.tolist()
            for dest,w in [(oof_sel,best),(oof_fix,360)]:
                tr=by_w[w].loc[tr_ids].reset_index(drop=True);te=by_w[w].loc[te_ids].reset_index(drop=True)
                state=fit_model_state(model,tr,COLS,seed=2026,device='cpu',horizon=3600)
                dest[outer_test],_=predict_model_state(state,te)
            d=base.iloc[outer_test].reset_index(drop=True)
            asel,bsel=score(d,oof_sel[outer_test]);afix,bfix=score(d,oof_fix[outer_test])
            rows.append({'model':model,'held_out_cohort':cohort,'selected_W_min':best,'n_episodes':len(d),'n_patients':d.patient_id.nunique(),
                         'selected_auroc':asel,'fixed6h_auroc':afix,'delta_auroc':asel-afix,'selected_brier':bsel,'fixed6h_brier':bfix,
                         'inner_training_scores':';'.join(f'{w}:{means[w]:.6f}' for w in WINDOWS)})
        # Resample patients within each cohort and recalculate censoring weights and macro metrics.
        rng=np.random.default_rng(20261218);deltas=[]
        cohorts=base.cohort.to_numpy();patients=base.patient_id.to_numpy()
        for _ in range(500):
            ds=[]
            for c in COHORTS:
                ci=np.flatnonzero(cohorts==c);pt=np.unique(patients[ci]);indices=[ci[patients[ci]==x] for x in pt]
                idx=np.concatenate([indices[j] for j in rng.integers(0,len(indices),len(indices))])
                sub=base.iloc[idx].reset_index(drop=True)
                a,_=score(sub,oof_sel[idx]);b,_=score(sub,oof_fix[idx]);ds.append(a-b)
            if np.isfinite(ds).all():deltas.append(float(np.mean(ds)))
        mr=[r for r in rows if r['model']==model and r['held_out_cohort'] in COHORTS]
        if len(mr)==4 and all(np.isfinite(r['delta_auroc']) for r in mr):
            rows.append({'model':model,'held_out_cohort':'equal_cohort_macro','n_episodes':len(base),'n_patients':base.patient_id.nunique(),
                         'selected_auroc':np.mean([r['selected_auroc'] for r in mr]),'fixed6h_auroc':np.mean([r['fixed6h_auroc'] for r in mr]),
                         'delta_auroc':np.mean([r['delta_auroc'] for r in mr]),'selected_brier':np.mean([r['selected_brier'] for r in mr]),
                         'fixed6h_brier':np.mean([r['fixed6h_brier'] for r in mr]),'delta_ci_lo':np.quantile(deltas,.025) if len(deltas)>=100 else np.nan,
                         'delta_ci_hi':np.quantile(deltas,.975) if len(deltas)>=100 else np.nan,'n_boot_valid':len(deltas)})
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
