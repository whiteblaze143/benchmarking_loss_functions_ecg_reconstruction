"""Compare retrospectively assigned onset vs time confirmation becomes available."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import patient_groups,bootstrap_sample
from fast_cox import Cox


def main():
 d=pd.read_parquet(PRIVATE/'sustained30.parquet');rows=[]
 for pop,z in [('Holter',d[d.cohort!='ZENODO']),('Vilnius',d[d.cohort=='ZENODO'])]:
  z=z[z.d10.notna()].reset_index(drop=True);x=z[['d10','b10']].to_numpy();event=z.terminated.to_numpy(bool);code=pd.factorize(z.cohort)[0];groups=patient_groups(z)
  for clock in ['onset','confirmation']:
   t=z.remaining_sec.to_numpy().copy()
   if clock=='confirmation':t[event]+=30
   fit=Cox(x,t,event,code);km=KaplanMeierFitter().fit(t,event_observed=event);bs=[]
   for rep in range(500):
    ix,_=bootstrap_sample(groups,rep)
    try:bs.append(np.exp(Cox(x[ix],t[ix],event[ix],code[ix]).beta[0]))
    except (ValueError,np.linalg.LinAlgError):continue
   rows.append(dict(population=pop,clock=clock,episodes=len(z),patients=z.patient_id.nunique(),events_by_60=int((event&(t<=3600)).sum()),censored_before_60=int(((~event)&(t<3600)).sum()),km_60=1-km.predict(3600),hr=np.exp(fit.beta[0]),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),valid=len(bs)))
 pd.DataFrame(rows).to_csv(BASE/'results/confirmation_clock_sensitivity.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
