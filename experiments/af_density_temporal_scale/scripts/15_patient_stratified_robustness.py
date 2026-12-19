"""Within/between and patient-stratified Cox across windows and cohort subsets."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import warnings

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/patient_stratified_robustness.csv'
SUBSETS={'all':['IRIDIA','LTAFDB','SHDB','ZENODO'],'without_ZENODO':['IRIDIA','LTAFDB','SHDB'],
         'without_LTAFDB':['IRIDIA','SHDB','ZENODO'],'ZENODO_only':['ZENODO'],'LTAFDB_only':['LTAFDB']}


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        for w in [30,60,120,180,360,720,1440,2880,4320,5760,7200]:
            raw=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet')
            for subset,cohorts in SUBSETS.items():
                d=raw[raw.cohort.isin(cohorts)&raw.w6h_density.notna()].copy()
                rem=pd.to_numeric(d.remaining_sec,errors='coerce');d['T']=np.minimum(np.maximum(rem,1e-3),3600)
                d['E']=((d.terminated.astype(bool))&(rem<=3600)).astype(int)
                d['burden']=10*pd.to_numeric(d.w6h_burden_full_window,errors='coerce')
                d['density']=10*pd.to_numeric(d.w6h_density,errors='coerce')
                d['previous_duration']=np.log1p(pd.to_numeric(d.exact_last_af_dur_sec,errors='coerce').fillna(0)/60)
                d['recovery']=np.log1p(pd.to_numeric(d.w6h_recency_sec,errors='coerce').fillna(0)/60)
                d['log_runs']=pd.to_numeric(d.w6h_log_runs,errors='coerce')
                d['longest_share']=pd.to_numeric(d.w6h_longest_share,errors='coerce')
                d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=['T','E','density','burden','previous_duration','recovery','log_runs','longest_share'])
                for col in ['density','burden']:
                    d[col+'_mean']=d.groupby('patient_id')[col].transform('mean')
                    d[col+'_within']=d[col]-d[col+'_mean']
                g=d.groupby('patient_id').agg(n=('E','size'),events=('E','sum'),density_range=('density',lambda x:x.max()-x.min()))
                informative=g[(g.n>=2)&(g.events>=1)&(g.density_range>1e-9)]
                base={'coverage':coverage,'W_min':w,'subset':subset,'n_episodes':len(d),'n_patients':d.patient_id.nunique(),'n_events':int(d.E.sum()),'n_patients_within_density_variation':len(g[(g.n>=2)&(g.density_range>1e-9)]),'n_informative_strata':len(informative)}
                for model in ['mundlak_burden_adjusted','mundlak_history_adjusted','patient_stratified']:
                    row={**base,'model':model,'status':'unsupported'}
                    if len(d)<30 or d.patient_id.nunique()<8 or d.E.sum()<10 or len(informative)<4:
                        rows.append(row);continue
                    try:
                        if model=='patient_stratified':
                            z=d[d.patient_id.isin(informative.index)].copy();z['cluster_id']=z.patient_id
                            cols=['T','E','patient_id','cluster_id','density','burden']
                            c=CoxPHFitter(penalizer=1e-4).fit(z[cols],duration_col='T',event_col='E',strata=['patient_id'],cluster_col='cluster_id',robust=True)
                            names=['density']
                        else:
                            cols=['T','E','cohort','patient_id','density_within','density_mean','burden_within','burden_mean']
                            if model=='mundlak_history_adjusted':cols+=['previous_duration','recovery','log_runs','longest_share']
                            c=CoxPHFitter(penalizer=1e-4).fit(d[cols],duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True)
                            names=['density_within','density_mean']
                        row['status']='fit'
                        for name in names:
                            b=float(c.params_[name]);se=float(c.summary.loc[name,'se(coef)'])
                            row.update({f'hr_{name}':np.exp(b),f'lo_{name}':np.exp(b-1.96*se),f'hi_{name}':np.exp(b+1.96*se),f'p_{name}':float(c.summary.loc[name,'p'])})
                    except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
                    rows.append(row)
            pd.DataFrame(rows).to_csv(OUT,index=False)
            print(coverage,w,'done',flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
