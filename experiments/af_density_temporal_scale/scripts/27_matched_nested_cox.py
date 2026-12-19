"""B0–B4 cohort-stratified Cox models on identical density-defined samples."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/matched_nested_cox.csv'
MODELS={'B0_burden':['burden10'],'B1_density':['density10'],'B2_both':['burden10','density10'],
        'B3_previous':['burden10','density10','previous','recovery'],
        'B4_history':['burden10','density10','previous','recovery','runs','longest']}


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        for w in [30,60,120,180,360,720,1440,2880,4320,5760,7200]:
            d=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet');d=d[d.w6h_density.notna()].copy()
            rem=pd.to_numeric(d.remaining_sec,errors='coerce');d['T']=np.minimum(np.maximum(rem,1e-3),3600)
            d['E']=((d.terminated.astype(bool))&(rem<=3600)).astype(int)
            d['burden10']=10*pd.to_numeric(d.w6h_burden_full_window,errors='coerce');d['density10']=10*pd.to_numeric(d.w6h_density,errors='coerce')
            d['previous']=np.log1p(pd.to_numeric(d.exact_last_af_dur_sec,errors='coerce').fillna(0)/60)
            d['recovery']=np.log1p(pd.to_numeric(d.w6h_recency_sec,errors='coerce').fillna(0)/60)
            d['runs']=pd.to_numeric(d.w6h_log_runs,errors='coerce');d['longest']=pd.to_numeric(d.w6h_longest_share,errors='coerce')
            # Require the complete union of inputs for every B0–B4 comparison.
            d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=['T','E','patient_id','cohort']+MODELS['B4_history'])
            for model,cols in MODELS.items():
                row={'W_min':w,'coverage':coverage,'model':model,'n_episodes':len(d),'n_patients':d.patient_id.nunique(),'n_events':int(d.E.sum()),'status':'unsupported'}
                if len(d)>=30 and d.patient_id.nunique()>=8 and d.E.sum()>=10 and all(d[c].std()>1e-9 for c in cols):
                    try:
                        c=CoxPHFitter(penalizer=1e-4).fit(d[['T','E','patient_id','cohort']+cols],duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True)
                        row['status']='fit'
                        for feature in ['density10','burden10']:
                            if feature in cols:
                                b=float(c.params_[feature]);se=float(c.summary.loc[feature,'se(coef)'])
                                row.update({f'hr_{feature}':np.exp(b),f'lo_{feature}':np.exp(b-1.96*se),f'hi_{feature}':np.exp(b+1.96*se)})
                    except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} B0–B4 matched model rows')


if __name__=='__main__':main()
