"""Exploratory bridging of short unknown gaps flanked by the same confirmed rhythm."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import warnings

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
builder=importlib.import_module('01_rebuild_timeframe_risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/agreement_bridging_sensitivity.csv'
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/bridged')
PRIVATE.mkdir(parents=True,exist_ok=True)


def bridge(iv,maxgap):
    out=iv.sort_values(['cohort','patient','record','start_sec']).copy()
    n=0
    for _,g in out.groupby(['cohort','patient','record'],sort=False):
        ids=g.index.to_numpy();r=g.rhythm.to_numpy();start=g.start_sec.to_numpy(float);end=g.end_sec.to_numpy(float)
        for i in range(1,len(g)-1):
            if r[i]=='unknown' and end[i]-start[i]<=maxgap and r[i-1]==r[i+1] and r[i-1] in ('AF','nonAF') and abs(end[i-1]-start[i])<1e-5 and abs(end[i]-start[i+1])<1e-5:
                out.at[ids[i],'rhythm']=r[i-1];n+=1
    return out,n


def main():
    original=builder.get_intervals();rows=[]
    for maxgap in [60,300]:
        iv,nbridged=bridge(original,maxgap)
        print('bridging',maxgap,'seconds, interval count',nbridged,flush=True)
        for w in builder.W_MIN:
            d=builder.m.extract_episodes_from_intervals(iv,lookback_sec=w*60,landmark_sec=360,horizon_sec=3600,max_unk_frac=.05,compute_denom_bounds=True)
            if d.empty:continue
            d.to_parquet(PRIVATE/f'bridged_{maxgap}_W{w}.parquet',index=False)
            for coverage,threshold in [('95pct',.05),('97.22pct',.0278),('99pct',.01),('100pct',0)]:
                for cohort,g in d[d.historical_unknown_fraction<=threshold+1e-9].groupby('cohort'):
                    g=g.copy();rem=pd.to_numeric(g.remaining_sec,errors='coerce')
                    g['T']=np.minimum(np.maximum(rem,1e-3),3600);g['E']=((g.terminated.astype(bool))&(rem<=3600)).astype(int)
                    g['burden10']=10*pd.to_numeric(g.w6h_burden_full_window,errors='coerce');g['density10']=10*pd.to_numeric(g.w6h_density,errors='coerce')
                    x=g[['T','E','patient_id','burden10','density10']].replace([np.inf,-np.inf],np.nan).dropna()
                    row={'max_gap_sec':maxgap,'W_min':w,'coverage_after_bridge':coverage,'cohort':cohort,'n_eligible':len(g),'n_patients':g.patient_id.nunique(),'n_density_defined':len(x),'n_events':int(x.E.sum()),'status':'measurement_only' if w==15 else 'unsupported'}
                    if w!=15 and len(x)>=30 and x.patient_id.nunique()>=8 and x.E.sum()>=10 and x.density10.std()>1e-9 and x.burden10.std()>1e-9:
                        try:
                            c=CoxPHFitter(penalizer=1e-4).fit(x,duration_col='T',event_col='E',cluster_col='patient_id',robust=True)
                            b=float(c.params_.density10);se=float(c.summary.loc['density10','se(coef)'])
                            row.update({'status':'fit','hr_density10':np.exp(b),'lo_density10':np.exp(b-1.96*se),'hi_density10':np.exp(b+1.96*se)})
                        except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
                    rows.append(row)
            pd.DataFrame(rows).to_csv(OUT,index=False)
            print('window',w,'minutes; rows',len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
