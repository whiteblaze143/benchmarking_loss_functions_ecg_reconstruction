"""Cohort-stratified burden-adjusted density models on natural and matched windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import warnings

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/natural_matched_associations.csv'
WINDOWS=[30,60,120,180,360,720,1440,2880,4320,5760,7200]


def fit(d,w,coverage,population):
    g=d[d.w6h_density.notna()].copy()
    rem=pd.to_numeric(g.remaining_sec,errors='coerce');g['T']=np.minimum(np.maximum(rem,1e-3),3600)
    g['E']=((g.terminated.astype(bool))&(rem<=3600)).astype(int)
    g['density10']=10*pd.to_numeric(g.w6h_density,errors='coerce');g['burden10']=10*pd.to_numeric(g.w6h_burden_full_window,errors='coerce')
    g=g[['T','E','cohort','patient_id','density10','burden10']].replace([np.inf,-np.inf],np.nan).dropna()
    row={'W_min':w,'coverage':coverage,'population':population,'n_episodes':len(g),'n_patients':g.patient_id.nunique(),'n_events':int(g.E.sum()),'n_cohorts':g.cohort.nunique(),'status':'unsupported'}
    if len(g)<30 or g.patient_id.nunique()<8 or g.E.sum()<10 or g.density10.std()<1e-9 or g.burden10.std()<1e-9:return row
    try:
        c=CoxPHFitter(penalizer=1e-4).fit(g,duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True)
        b=float(c.params_.density10);se=float(c.summary.loc['density10','se(coef)'])
        row.update({'status':'fit','hr_density10':np.exp(b),'lo_density10':np.exp(b-1.96*se),'hi_density10':np.exp(b+1.96*se),'p_density10':float(c.summary.loc['density10','p'])})
    except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
    return row


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        ref=pd.read_parquet(PRIVATE/f'riskset_W360_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
        for w in WINDOWS:
            d=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
            rows.append(fit(d,w,coverage,'natural'))
            ids=set(d.index)&set(ref.index)
            ids=sorted(i for i in ids if pd.notna(d.loc[i,'w6h_density']) and pd.notna(ref.loc[i,'w6h_density']))
            rows.append(fit(d.loc[ids],w,coverage,'matched_to_6h'))
            rows.append({**fit(ref.loc[ids],360,coverage,'matched_6h_reference'),'compared_W_min':w})
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} association rows')


if __name__=='__main__':main()
