"""Verify historical Cox targets on the real beat-harmonized replay."""
import pandas as pd
import numpy as np
from run_real_data_audit import _fit_cox
p='outputs/audit_v2/canonical_replayed_episode_table.parquet';d=pd.read_parquet(p);d=d[d.density_defined==1].copy();d['last_seconds']=np.log1p(d.prev_af_dur_s);d['recency_seconds']=np.log1p(d.inter_ep_interval_s.fillna(21600));sub=d.groupby('patient_id').filter(lambda g:len(g)>=2 and g.terminated.sum()>=1)
models=[('burden_density',d,['density_10','burden_10'],['cohort'],'patient_id'),('patient_stratified',sub,['density_10','burden_10'],['patient_id'],'patient_id'),('history_adjusted',d,['density_10','burden_10','log1p_n_runs','last_seconds','recency_seconds','longest_run_share'],['cohort'],'patient_id')]
rows=[]
for name,z,cols,strata,cluster in models:
 f=_fit_cox(z,cols,strata,cluster);r=f[f.term=='density_10'].iloc[0];rows.append(dict(model=name,episodes=int(r.n_ep),patients=int(r.n_pt),hr=r.hr,lo=r.ci_lo,hi=r.ci_hi))
o=pd.DataFrame(rows);o.to_csv('outputs/audit_v2/canonical_cox_replay.csv',index=False);print(o.to_string(index=False))
