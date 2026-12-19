"""Compare matched 1h and 6h histories under sustained termination definitions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import RISK,load,counts,fitted,patient_groups,bootstrap_sample
from fast_cox import Cox
from sustained_endpoint import build


def main():
    a=load(RISK/'riskset_W60_L6_H60_strict100.parquet');b=load(RISK/'riskset_W360_L6_H60_strict100.parquet');a=a[(a.cohort!='ZENODO')&a.d10.notna()].set_index('episode_id');b=b[(b.cohort!='ZENODO')&b.d10.notna()].set_index('episode_id');ids=sorted(set(a.index)&set(b.index));a=a.loc[ids].reset_index();b=b.loc[ids].reset_index();ep=build();rows=[];paired=[]
    for subgroup in ['all','multirun_both']:
        mask=np.ones(len(a),bool) if subgroup=='all' else ((a.w6h_runs.to_numpy()>=2)&(b.w6h_runs.to_numpy()>=2));aa=a.loc[mask].reset_index(drop=True);bb=b.loc[mask].reset_index(drop=True)
        for q in [0,10,30,60]:
            e=ep[ep.confirmation==q].set_index('episode_id').loc[aa.episode_id];t=e.remaining_sec.to_numpy();ev=e.terminated.to_numpy(bool);code=pd.factorize(aa.cohort)[0];groups=patient_groups(aa);fits=[]
            for window,z in [(1,aa),(6,bb)]:
                for specification,cols in [('burden',['d10','b10']),('prior_duration',['d10','b10','log_exact_last_dur'])]:
                    x=z[cols].to_numpy();c=Cox(x,t,ev,code);s=[]
                    for rep in range(500):
                        ix,_=bootstrap_sample(groups,rep)
                        try:s.append(np.exp(Cox(x[ix],t[ix],ev[ix],code[ix]).beta[0]))
                        except (ValueError,np.linalg.LinAlgError):continue
                    rows.append(dict(subgroup=subgroup,confirmation_sec=q,window_hours=window,specification=specification,episodes=len(z),patients=z.patient_id.nunique(),terminations=int(ev.sum()),hr=np.exp(c.beta[0]),lo=np.quantile(s,.025),hi=np.quantile(s,.975),valid=len(s)))
                    if specification=='burden':fits.append(x)
            x,y=fits;point=Cox(x,t,ev,code).beta[0]-Cox(y,t,ev,code).beta[0];bs=[]
            for rep in range(500):
                ix,_=bootstrap_sample(groups,rep)
                try:bs.append(Cox(x[ix],t[ix],ev[ix],code[ix]).beta[0]-Cox(y[ix],t[ix],ev[ix],code[ix]).beta[0])
                except (ValueError,np.linalg.LinAlgError):continue
            paired.append(dict(subgroup=subgroup,confirmation_sec=q,episodes=len(aa),patients=aa.patient_id.nunique(),log_hr_difference=point,lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),valid=len(bs)))
        print(subgroup,flush=True)
    pd.DataFrame(rows).to_csv(BASE/'results/short_window_sustained_models.csv',index=False);pd.DataFrame(paired).to_csv(BASE/'results/short_window_sustained_contrasts.csv',index=False)
if __name__=='__main__':main()
