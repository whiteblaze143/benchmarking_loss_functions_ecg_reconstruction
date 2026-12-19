import sys
import numpy as np
import pandas as pd
sys.path.insert(0,'experiments/af_density_final_clinical_inference/scripts')
from common import reference,patient_groups,bootstrap_sample
from fast_cox import Cox
ep=pd.read_parquet('/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local/frozen_endpoints.parquet');rows=[]
for cohort,z in reference('holter').groupby('cohort'):
 z=z.reset_index(drop=True);x=z[['d10','b10']].to_numpy();code=np.zeros(len(z),int);groups=patient_groups(z);f=[]
 for q in [0,30]:
  e=ep[ep.confirmation==q].set_index('episode_id').loc[z.episode_id];t=e.remaining_sec.to_numpy();ev=e.terminated.to_numpy(bool);fit=Cox(x,t,ev,code);bs=[]
  for rep in range(500):
   ix,_=bootstrap_sample(groups,rep)
   try:bs.append(np.exp(Cox(x[ix],t[ix],ev[ix],code[ix]).beta[0]))
   except (ValueError,np.linalg.LinAlgError):pass
  rows.append((cohort,q,len(z),z.patient_id.nunique(),int(ev.sum()),np.exp(fit.beta[0]),*np.quantile(bs,[.025,.975]),len(bs)))
print('cohort q episodes patients events HR bootstrap_lo bootstrap_hi valid')
for r in rows:print(*r)
