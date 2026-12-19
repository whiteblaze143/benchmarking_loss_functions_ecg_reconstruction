"""Re-extract selected lookbacks under confirmed non-AF gap-merging thresholds."""
from pathlib import Path
import importlib
import sys
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
builder=importlib.import_module('01_rebuild_timeframe_risksets')
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/nonaf_gap_merging')
PRIVATE.mkdir(parents=True,exist_ok=True)
OUT=ROOT/'experiments/af_density_temporal_scale/results/nonaf_gap_merging.csv'


def main():
    iv=builder.get_intervals();rows=[]
    for gap in [0,5,10,30,60,120]:
        for w in [60,180,360,2880]:
            d=builder.m.extract_episodes_from_intervals(iv,lookback_sec=w*60,landmark_sec=360,horizon_sec=3600,
                                                        max_unk_frac=.05,bridge_gap_sec=gap,compute_denom_bounds=True)
            if d.empty:continue
            d.to_parquet(PRIVATE/f'riskset_W{w}_gap{gap}.parquet',index=False)
            for coverage,threshold in [('strict100',0.),('coverage95',.05)]:
                base=d[d.historical_unknown_fraction<=threshold+1e-9]
                for subset,cohorts in [('all',['IRIDIA','LTAFDB','SHDB','ZENODO']),('without_LTAFDB',['IRIDIA','SHDB','ZENODO']),('zenodo',['ZENODO'])]:
                    g=base[base.cohort.isin(cohorts)&base.w6h_density.notna()].copy()
                    rem=pd.to_numeric(g.remaining_sec,errors='coerce');g['T']=np.minimum(np.maximum(rem,1e-3),3600)
                    g['E']=((g.terminated.astype(bool))&(rem<=3600)).astype(int)
                    g['burden10']=10*pd.to_numeric(g.w6h_burden_full_window,errors='coerce');g['density10']=10*pd.to_numeric(g.w6h_density,errors='coerce')
                    x=g[['T','E','cohort','patient_id','burden10','density10']].replace([np.inf,-np.inf],np.nan).dropna()
                    row={'gap_sec':gap,'W_min':w,'coverage':coverage,'subset':subset,'n_episodes':len(x),'n_patients':x.patient_id.nunique(),'n_events':int(x.E.sum()),'status':'unsupported'}
                    if len(x)>=30 and x.patient_id.nunique()>=8 and x.E.sum()>=10 and x.density10.std()>1e-9 and x.burden10.std()>1e-9:
                        try:
                            c=CoxPHFitter(penalizer=1e-4).fit(x,duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True)
                            b=float(c.params_.density10);se=float(c.summary.loc['density10','se(coef)'])
                            row.update({'status':'fit','hr_density10':np.exp(b),'lo_density10':np.exp(b-1.96*se),'hi_density10':np.exp(b+1.96*se)})
                        except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
                    rows.append(row)
            pd.DataFrame(rows).to_csv(OUT,index=False)
            print('gap',gap,'window',w,'complete',flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
