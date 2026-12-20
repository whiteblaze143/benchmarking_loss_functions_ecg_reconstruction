"""Compare raw-parser and locked onsets without exporting patient-level joins."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path('outputs/audit_v2');MAN=Path('/data/mithunmanivannan/datasets/zenodo_23921320/four_cohort_extension_local/manifest_holter_3cohort.parquet')
raw=pd.concat([pd.read_parquet(OUT/f'baseline_probe_{c}.parquet') for c in ['IRIDIA-AF','LTAFDB','SHDB-AF']],ignore_index=True);locked=pd.read_parquet(MAN)
raw['canonical_cohort']=raw.cohort.map({'IRIDIA-AF':'IRIDIA','SHDB-AF':'SHDB','LTAFDB':'LTAFDB'});raw['rec']=raw.apply(lambda r:r.record_id[len(r.cohort)+1:] if r.cohort!='IRIDIA-AF' else r.record_id[len('IRIDIA_'):],axis=1);locked['rec']=locked.record.astype(str)
# Compare available records separately. At each tolerance, each row is used at most once.
rows=[]
for c in ['IRIDIA','LTAFDB','SHDB']:
 a=raw[raw.canonical_cohort==c];b=locked[locked.cohort==c]
 for tol in [.001,1,5,30]:
  n=0;dif=[]
  for rec in set(a.rec)|set(b.rec):
   aa=a.loc[a.rec==rec,'onset_s'].to_numpy();bb=b.loc[b.rec==rec,'onset_sec'].to_numpy();pairs=sorted((abs(float(x-y)),i,j) for i,x in enumerate(aa) for j,y in enumerate(bb) if abs(x-y)<=tol+1e-9);ua=set();ub=set()
   for delta,i,j in pairs:
    if i not in ua and j not in ub:ua.add(i);ub.add(j);dif.append(delta)
   n+=len(ua)
  rows.append(dict(cohort=c,tolerance_sec=tol,raw_episodes=len(a),locked_episodes=len(b),matched=n,raw_only=len(a)-n,locked_only=len(b)-n,max_matched_delta=max(dif,default=np.nan),raw_unknown_history=int((a.unknown_frac_lookback>1e-9).sum())))
pd.DataFrame(rows).to_csv(OUT/'baseline_reconciliation.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
