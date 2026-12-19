"""Refit patient bootstrap for 48h versus 6h on matched Zenodo episodes."""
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
common=importlib.import_module('23_refit_prediction_bootstrap')
OUT=ROOT/'experiments/af_density_temporal_scale/results/refit_48h_zenodo.csv'


def main():
    ref=pd.read_parquet(PRIVATE/'riskset_W360_L6_H60_coverage95.parquet').set_index('episode_id',drop=False)
    alt=pd.read_parquet(PRIVATE/'riskset_W2880_L6_H60_coverage95.parquet').set_index('episode_id',drop=False)
    ids=sorted(i for i in set(alt.index)&set(ref.index) if alt.loc[i,'cohort']=='ZENODO' and pd.notna(alt.loc[i,'w6h_density']) and pd.notna(ref.loc[i,'w6h_density']))
    alt=alt.loc[ids];ref=ref.loc[ids];groups=alt.patient_id.to_numpy()
    folds=list(GroupKFold(n_splits=5).split(alt,groups=groups));rows=[]
    for model in ['M03_RegDiscreteLogit','M17_LogisticHazard']:
        rng=np.random.default_rng(20261218);values=[]
        for rep in range(100):
            merged=[];predictions={('alt','A5_ConvHistory_Pers'):[],('alt','A6_Pers_Density'):[],('six','A5_ConvHistory_Pers'):[],('six','A6_Pers_Density'):[]}
            try:
                for train,test in folds:
                    tr=common.boot_ids(alt.iloc[train],rng);te=common.boot_ids(alt.iloc[test],rng)
                    merged.append(alt.loc[te])
                    for label,source in [('alt',alt),('six',ref)]:
                        dtr=source.loc[tr].reset_index(drop=True);dte=source.loc[te].reset_index(drop=True)
                        for arm in ['A5_ConvHistory_Pers','A6_Pers_Density']:
                            state=fit_model_state(model,dtr,LOCKED_ARMS[arm],seed=2026,device='cpu',horizon=3600)
                            p,_=predict_model_state(state,dte);predictions[(label,arm)].extend(p)
                merged=pd.concat(merged,ignore_index=True)
                scores={k:common.score(merged,np.asarray(v)) for k,v in predictions.items()}
                if not np.isfinite(list(scores.values())).all():continue
                a=scores[('alt','A6_Pers_Density')]-scores[('alt','A5_ConvHistory_Pers')]
                b=scores[('six','A6_Pers_Density')]-scores[('six','A5_ConvHistory_Pers')]
                values.append((a,b,a-b))
            except Exception:pass
            if (rep+1)%20==0:print(model,'rep',rep+1,'valid',len(values),flush=True)
        row={'model':model,'coverage':'coverage95','validation':'zenodo_internal_patient_grouped','W_min':2880,'n_episodes':len(alt),'n_patients':alt.patient_id.nunique(),'n_boot_requested':100,'n_boot_valid':len(values)}
        if len(values)>=60:
            z=np.asarray(values)
            for j,key in enumerate(['delta_48h','delta_6h','delta_difference']):
                row[key+'_median']=float(np.median(z[:,j]));row[key+'_ci_lo']=float(np.quantile(z[:,j],.025));row[key+'_ci_hi']=float(np.quantile(z[:,j],.975))
        rows.append(row);pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
