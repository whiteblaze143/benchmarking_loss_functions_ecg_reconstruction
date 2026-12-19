"""Compare stage-one AF intervals with beat-harmonized run boundaries."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];old=Path('/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0')
raw=pd.read_parquet(old/'stage1/rhythm_intervals.parquet');runs=pd.read_parquet(old/'stage2/runs_g0.parquet');rows=[]
for (cohort,patient,record),z in raw.groupby(['cohort','patient','record']):
    x=z[z.rhythm=='AF'].sort_values('start_sec');y=runs[(runs.cohort==cohort)&(runs.patient==patient)&(runs.record==record)].sort_values('onset_sec');
    for side,frame,comparison,start,end in [('raw',x,y,'start_sec','end_sec'),('beat',y,x,'onset_sec','offset_sec')]:
        for r in frame.itertuples():
            a,b=getattr(r,start),getattr(r,end);s,e=('onset_sec','offset_sec') if side=='raw' else ('start_sec','end_sec');overlap=np.maximum(0,np.minimum(b,comparison[e].to_numpy())-np.maximum(a,comparison[s].to_numpy()));
            if len(overlap)==0 or overlap.max()<=0:rows.append(dict(cohort=cohort,source=side,status='unmatched'));continue
            j=int(np.argmax(overlap));u=comparison.iloc[j];rows.append(dict(cohort=cohort,source=side,status='matched',onset_difference_sec=float((u[s]-a) if side=='raw' else (a-u[s])),offset_difference_sec=float((u[e]-b) if side=='raw' else (b-u[e])),overlap_sec=overlap[j]))
d=pd.DataFrame(rows);out=[]
for (cohort,side),g in d.groupby(['cohort','source']):
    m=g[g.status=='matched'];r=dict(cohort=cohort,source=side,total=len(g),matched=len(m),unmatched=(g.status=='unmatched').sum())
    for v in ['onset_difference_sec','offset_difference_sec']:
        r[v+'_median']=m[v].median();r[v+'_absolute_95th']=m[v].abs().quantile(.95);r[v+'_absolute_max']=m[v].abs().max();r[v+'_over_1s']=(m[v].abs()>1).sum();r[v+'_over_10s']=(m[v].abs()>10).sum()
    out.append(r)
pd.DataFrame(out).to_csv(ROOT/'results/boundary_comparison.csv',index=False)
