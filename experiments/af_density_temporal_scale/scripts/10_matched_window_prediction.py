"""Matched natural-history prediction across windows using identical episode IDs."""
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

OUT=ROOT/'experiments/af_density_temporal_scale/results/matched_window_prediction.csv'
COHORTS=['IRIDIA','LTAFDB','SHDB','ZENODO']
WINDOWS=[30,60,120,180,360,720,1440,2880,4320,5760,7200]
MODELS=['M03_RegDiscreteLogit','M17_LogisticHazard']
ARMS=['A1_Burden','A2_Burden_Density','A3_ConvHistory','A4_ConvHistory_Density','A5_ConvHistory_Pers','A6_Pers_Density']


def metrics(df,p):
    out={}
    for c in COHORTS:
        m=(df.cohort==c).to_numpy()
        if not m.any() or not np.isfinite(p[m]).all():
            out[c]=(np.nan,np.nan);continue
        _,y,w=metric.corrected_ipcw_B_numpy(df.remaining_sec.to_numpy(float)[m],df.terminated.to_numpy(int)[m],3600)
        a,b,_=metric.fast_weighted_auroc_and_briers(y,w,p[m]);out[c]=(a,b)
    return out


def main():
    all_results=[]
    for coverage in ['strict100','coverage95']:
        refs={}
        for w in WINDOWS:
            f=PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet'
            refs[w]=pd.read_parquet(f).set_index('episode_id',drop=False)
        common=set.intersection(*(set(refs[w].index) for w in [60,120,180,360,720]))
        for w in WINDOWS:
            regimes=[('pairwise_6h',set(refs[w].index)&set(refs[360].index))]
            if w in [60,120,180,360,720]:regimes.append(('common_1_2_3_6_12h',common))
            for regime,ids in regimes:
                density_ids={i for i in ids if pd.notna(refs[w].loc[i,'w6h_density']) and pd.notna(refs[360].loc[i,'w6h_density'])}
                if regime.startswith('common'):
                    density_ids={i for i in density_ids if all(pd.notna(refs[x].loc[i,'w6h_density']) for x in [60,120,180,360,720])}
                ids=sorted(density_ids)
                d=refs[w].loc[ids].reset_index(drop=True)
                status='supported' if len(d)>=30 and d.patient_id.nunique()>=10 and len(d.cohort.unique())>=2 else 'unsupported'
                base={'W_min':w,'coverage':coverage,'regime':regime,'n_common_eligible':len(regimes[0][1]) if regime=='pairwise_6h' else len(common),'n_density_defined':len(d),'n_patients':d.patient_id.nunique(),'n_events_60m':int(((d.terminated==1)&(d.remaining_sec<=3600)).sum()),'status':status}
                if status!='supported':all_results.append(base);continue
                fixed=refs[360].loc[ids].reset_index(drop=True).copy()
                fixed['alternative_burden']=d.w6h_burden_full_window.to_numpy(float)
                fixed['alternative_density']=d.w6h_density.to_numpy(float)
                for model in MODELS:
                    specs=[(arm,d,LOCKED_ARMS[arm]) for arm in ARMS]+[
                        ('fixed6h_A5_plus_W_burden',fixed,LOCKED_ARMS['A5_ConvHistory_Pers']+['alternative_burden']),
                        ('fixed6h_A5_plus_W_burden_density',fixed,LOCKED_ARMS['A5_ConvHistory_Pers']+['alternative_burden','alternative_density'])]
                    for arm,features,columns in specs:
                        p=np.full(len(features),np.nan)
                        error=''
                        for cohort in sorted(features.cohort.unique()):
                            m=(features.cohort==cohort).to_numpy()
                            tr=features.loc[~m].reset_index(drop=True);te=features.loc[m].reset_index(drop=True)
                            try:
                                state=fit_model_state(model,tr,columns,seed=2026,device='cpu',horizon=3600)
                                p[m],_=predict_model_state(state,te)
                            except Exception as exc:error=type(exc).__name__;break
                        out=metrics(d,p)
                        vals=[out[c][0] for c in COHORTS]
                        macro=float(np.mean(vals)) if all(np.isfinite(vals)) else np.nan
                        row={**base,'model':model,'arm':arm,'error':error,'macro_auroc_four_cohorts':macro}
                        for c,(auc,bs) in out.items():row.update({f'auroc_{c}':auc,f'brier_{c}':bs})
                        all_results.append(row)
            pd.DataFrame(all_results).to_csv(OUT,index=False)
            print(coverage,w,'done',flush=True)


if __name__=='__main__':main()
