"""Patient-contribution and patient-weighted sensitivity for selected windows."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/patient_influence.csv'


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        for w in [60,180,360,2880]:
            d=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet')
            d=d[d.w6h_density.notna()].copy();rem=pd.to_numeric(d.remaining_sec,errors='coerce')
            d['T']=np.minimum(np.maximum(rem,1e-3),3600);d['E']=((d.terminated.astype(bool))&(rem<=3600)).astype(int)
            d['burden10']=10*pd.to_numeric(d.w6h_burden_full_window,errors='coerce');d['density10']=10*pd.to_numeric(d.w6h_density,errors='coerce')
            d['prevdur']=np.log1p(pd.to_numeric(d.exact_last_af_dur_sec,errors='coerce').fillna(0)/60)
            d['recovery']=np.log1p(pd.to_numeric(d.w6h_recency_sec,errors='coerce').fillna(0)/60)
            d['runs']=pd.to_numeric(d.w6h_log_runs,errors='coerce');d['longest']=pd.to_numeric(d.w6h_longest_share,errors='coerce')
            ordered=d.patient_id.value_counts().index.tolist()
            for scenario in ['all','drop_top1','drop_top2','drop_top3','patient_weighted','without_LTAFDB','without_ZENODO','zenodo_only']:
                if scenario.startswith('drop_top'):x=d[~d.patient_id.isin(ordered[:int(scenario[-1])])].copy()
                elif scenario=='without_LTAFDB':x=d[d.cohort!='LTAFDB'].copy()
                elif scenario=='without_ZENODO':x=d[d.cohort!='ZENODO'].copy()
                elif scenario=='zenodo_only':x=d[d.cohort=='ZENODO'].copy()
                else:x=d.copy()
                x['weight']=1/x.groupby('patient_id').patient_id.transform('size')
                x['weight']=x.weight*(len(x)/x.weight.sum()) if len(x) else x.weight
                for model,cols in [('burden_adjusted',['burden10','density10']),('history_adjusted',['burden10','density10','prevdur','recovery','runs','longest'])]:
                    covars=['T','E','cohort','patient_id']+cols+(['weight'] if scenario=='patient_weighted' else [])
                    g=x[covars].replace([np.inf,-np.inf],np.nan).dropna()
                    row={'coverage':coverage,'W_min':w,'scenario':scenario,'model':model,'n_episodes':len(g),'n_patients':g.patient_id.nunique(),'n_events':int(g.E.sum()),'status':'unsupported'}
                    if len(g)>=30 and g.patient_id.nunique()>=8 and g.E.sum()>=10 and all(g[c].std()>1e-9 for c in cols):
                        try:
                            c=CoxPHFitter(penalizer=1e-4).fit(g,duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True,weights_col='weight' if scenario=='patient_weighted' else None)
                            b=float(c.params_.density10);se=float(c.summary.loc['density10','se(coef)'])
                            row.update({'status':'fit','hr_density10':np.exp(b),'lo_density10':np.exp(b-1.96*se),'hi_density10':np.exp(b+1.96*se)})
                        except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
                    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} patient influence and weighting rows')


if __name__=='__main__':main()
