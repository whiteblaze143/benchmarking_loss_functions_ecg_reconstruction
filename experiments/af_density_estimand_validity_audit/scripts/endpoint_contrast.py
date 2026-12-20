"""Paired patient bootstrap for the change in density coefficient by endpoint."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,patient_groups,bootstrap_sample
from fast_cox import Cox
from sustained_endpoint import build


def main():
    ep=build();rows=[]
    for population in ['holter','zenodo']:
        z=reference(population);groups=patient_groups(z);x=z[['d10','b10']].to_numpy();code=pd.factorize(z.cohort)[0];baseline=ep[ep.confirmation==0].set_index('episode_id').loc[z.episode_id];t0=baseline.remaining_sec.to_numpy();e0=baseline.terminated.to_numpy(bool)
        for threshold in [10,30,60,120,300]:
            e=ep[ep.confirmation==threshold].set_index('episode_id').loc[z.episode_id];t=e.remaining_sec.to_numpy();ev=e.terminated.to_numpy(bool);point=Cox(x,t,ev,code).beta[0]-Cox(x,t0,e0,code).beta[0];bs=[]
            for rep in range(500):
                ix,_=bootstrap_sample(groups,rep)
                try:bs.append(Cox(x[ix],t[ix],ev[ix],code[ix]).beta[0]-Cox(x[ix],t0[ix],e0[ix],code[ix]).beta[0])
                except (ValueError,np.linalg.LinAlgError):continue
            rows.append(dict(population=population,confirmation_sec=threshold,episodes=len(z),patients=z.patient_id.nunique(),log_hr_difference=point,lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),valid=len(bs)))
    pd.DataFrame(rows).to_csv(BASE/'results/endpoint_paired_contrasts.csv',index=False)
if __name__=='__main__':main()
