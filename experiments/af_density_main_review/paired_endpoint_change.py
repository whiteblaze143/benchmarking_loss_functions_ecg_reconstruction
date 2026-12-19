import sys
import numpy as np
import pandas as pd
sys.path.insert(0,'experiments/af_density_final_clinical_inference/scripts')
from common import reference,patient_groups,bootstrap_sample
from fast_cox import Cox
p='/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local/frozen_endpoints.parquet'
ep=pd.read_parquet(p)
for population in ['holter','zenodo']:
 z=reference(population);x=z[['d10','b10']].to_numpy();code=pd.factorize(z.cohort)[0];groups=patient_groups(z);data=[]
 for q in [0,30]:
  e=ep[ep.confirmation==q].set_index('episode_id').loc[z.episode_id]; data.append((e.remaining_sec.to_numpy(),e.terminated.to_numpy(bool)))
 t0,e0=data[0];t1,e1=data[1];point=Cox(x,t1,e1,code).beta[0]-Cox(x,t0,e0,code).beta[0];bs=[]
 for rep in range(500):
  ix,_=bootstrap_sample(groups,rep)
  try:bs.append(Cox(x[ix],t1[ix],e1[ix],code[ix]).beta[0]-Cox(x[ix],t0[ix],e0[ix],code[ix]).beta[0])
  except (ValueError,np.linalg.LinAlgError):pass
 print(population,'n',len(z),'patients',z.patient_id.nunique(),'delta log HR',point,'CI',np.quantile(bs,[.025,.975]),'valid',len(bs),flush=True)
