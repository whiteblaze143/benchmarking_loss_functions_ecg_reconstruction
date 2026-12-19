"""Paired patient bootstrap with model refitting for 1h/3h versus 6h windows."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
from importlib import import_module
metric=import_module('01_ipcw_audit_and_reeval')
OUT=ROOT/'experiments/af_density_temporal_scale/results/refit_prediction_bootstrap.csv'
COHORTS=['IRIDIA','LTAFDB','SHDB','ZENODO']


def score(df,p):
    _,y,w=metric.corrected_ipcw_B_numpy(df.remaining_sec.to_numpy(float),df.terminated.to_numpy(int),3600)
    return metric.fast_weighted_auroc_and_briers(y,w,p)[0]


def boot_ids(d,rng):
    pts=d.patient_id.unique();groups=[d.loc[d.patient_id==p,'episode_id'].tolist() for p in pts]
    return [ep for j in rng.integers(0,len(pts),len(pts)) for ep in groups[j]]


def replicate(alt,ref,model,rng):
    vals=[]
    for heldout in COHORTS:
        tr=[]
        for c in COHORTS:
            if c!=heldout:tr.extend(boot_ids(alt[alt.cohort==c],rng))
        te=boot_ids(alt[alt.cohort==heldout],rng)
        estimates={}
        for label,source in [('alt',alt),('six',ref)]:
            train=source.loc[tr].reset_index(drop=True);test=source.loc[te].reset_index(drop=True)
            for arm in ['A5_ConvHistory_Pers','A6_Pers_Density']:
                state=fit_model_state(model,train,LOCKED_ARMS[arm],seed=2026,device='cpu',horizon=3600)
                p,_=predict_model_state(state,test);estimates[(label,arm)]=score(test,p)
        if not np.isfinite(list(estimates.values())).all():return None
        da=estimates[('alt','A6_Pers_Density')]-estimates[('alt','A5_ConvHistory_Pers')]
        d6=estimates[('six','A6_Pers_Density')]-estimates[('six','A5_ConvHistory_Pers')]
        vals.append((da,d6,da-d6))
    return np.mean(vals,axis=0)


def main():
    rows=[]
    for w in [60,180]:
        ref=pd.read_parquet(PRIVATE/'riskset_W360_L6_H60_strict100.parquet').set_index('episode_id',drop=False)
        alt=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_strict100.parquet').set_index('episode_id',drop=False)
        ids=sorted(i for i in set(alt.index)&set(ref.index) if pd.notna(alt.loc[i,'w6h_density']) and pd.notna(ref.loc[i,'w6h_density']))
        alt=alt.loc[ids];ref=ref.loc[ids]
        for model in ['M03_RegDiscreteLogit','M17_LogisticHazard']:
            rng=np.random.default_rng(20261218);values=[];n_error=0
            for rep in range(100):
                try:
                    v=replicate(alt,ref,model,rng)
                    if v is not None:values.append(v)
                except Exception:n_error+=1
                if (rep+1)%20==0:print('W',w,model,'rep',rep+1,'valid',len(values),flush=True)
            row={'W_min':w,'model':model,'coverage':'strict100','n_episodes':len(alt),'n_patients':alt.patient_id.nunique(),'n_boot_requested':100,'n_boot_valid':len(values),'n_failed':100-len(values),'uncertainty':'patient_bootstrap_with_model_refitting'}
            if len(values)>=60:
                z=np.asarray(values)
                for j,key in enumerate(['delta_alt','delta_6h','delta_difference']):
                    row[key+'_median']=float(np.median(z[:,j]));row[key+'_ci_lo']=float(np.quantile(z[:,j],.025));row[key+'_ci_hi']=float(np.quantile(z[:,j],.975))
            rows.append(row);pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
