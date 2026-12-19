"""Zenodo-only patient-grouped M03/M17 validation for multi-day lookbacks."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(Path(__file__).parent))
pred=importlib.import_module('03_predict_timeframe_sweep')


def main():
    rows=[]
    for cov in ['strict100','coverage95','coverage9722','coverage99']:
        for w in [1440,2880,4320,5760,7200]:
            f=PRIVATE/f'riskset_W{w}_L6_H60_{cov}.parquet'
            d=pd.read_parquet(f);d=d[(d.cohort=='ZENODO')&d.w6h_density.notna()].reset_index(drop=True)
            t=np.maximum(d.remaining_sec.to_numpy(float),1e-3);e=d.terminated.to_numpy(int)
            cases=int(((e==1)&(t<=3600)).sum());controls=int((t>3600).sum()+((t==3600)&(e==0)).sum())
            base={'W_min':w,'coverage':cov,'validation':'zenodo_internal_patient_grouped','n_episodes':len(d),'n_patients':d.patient_id.nunique(),'cases':cases,'controls':controls}
            if len(d)<30 or d.patient_id.nunique()<8 or cases<5 or controls<5:
                rows.append({**base,'status':'unsupported'});continue
            _,y,weights=pred.compute_ipcw_weights(t,e,3600)
            groups=d.patient_id.to_numpy();splitter=GroupKFold(n_splits=5)
            for model in pred.MODELS:
                out={}
                for arm in pred.ARMS:
                    p=np.full(len(d),np.nan);error=''
                    for tr,te in splitter.split(d,groups=groups):
                        try:
                            state=fit_model_state(model,d.iloc[tr].reset_index(drop=True),LOCKED_ARMS[arm],seed=2026,device='cpu',horizon=3600)
                            p[te],_=predict_model_state(state,d.iloc[te].reset_index(drop=True))
                        except Exception as exc:error=type(exc).__name__;break
                    auc,brier=pred.score(y,weights,p);out[arm]=p
                    rows.append({**base,'model':model,'arm':arm,'status':'fit' if np.isfinite(auc) else 'failed','error':error,'auroc':auc,'ipcw_brier':brier})
                p0=out[pred.ARMS[0]];p1=out[pred.ARMS[1]]
                if np.isfinite(p0).all() and np.isfinite(p1).all():
                    lo,hi,n=pred.patient_bootstrap_delta(t,e,3600,p0,p1,groups)
                    rows[-1].update({'delta_A6_minus_A5':pred.score(y,weights,p1)[0]-pred.score(y,weights,p0)[0],'delta_ci_lo':lo,'delta_ci_hi':hi,'n_boot_valid':n})
            pd.DataFrame(rows).to_csv(ROOT/'experiments/af_density_temporal_scale/results/zenodo_internal_multiday.csv',index=False)
            print(cov,w,'done',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'experiments/af_density_temporal_scale/results/zenodo_internal_multiday.csv',index=False)


if __name__=='__main__':main()
