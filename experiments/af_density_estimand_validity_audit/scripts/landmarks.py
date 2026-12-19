"""Known-onset AF landmark sensitivity, history fixed at the initial onset."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import MODELS,counts,fitted,patient_groups,bootstrap_sample,km_prob
from fast_cox import Cox
from timelines import read_timelines,extension
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local')


def main():
    path=PRIVATE/'all_onset_riskset.parquet'
    if path.exists():d=pd.read_parquet(path)
    else:
        d=extension.extract_episodes_from_intervals(read_timelines(),landmark_sec=0,horizon_sec=3600)
        d.to_parquet(path,index=False)
    d['b10']=10*d.w6h_burden;d['d10']=10*d.w6h_density
    rows=[];fail=[]
    for population in ['Holter','ZENODO']:
        a=d[d.cohort!='ZENODO'] if population=='Holter' else d[d.cohort=='ZENODO']
        for landmark in [0,30,60,120,300,360,600,900,1800,3600]:
            eligible=a[a.dur_sec>landmark].copy()
            eligible['remaining_sec']=eligible.dur_sec-landmark;eligible['terminated']=eligible.termination_event.astype(bool)
            for cohort,group in [('all',eligible),*list(eligible.groupby('cohort'))]:
                for horizon_name,h in [('after_landmark',3600),('from_onset',3600-landmark)]:
                    if h<=0:continue
                    for sample,z in [('eligible',group),('density_defined',group[group.d10.notna()])]:
                        z=z.reset_index(drop=True);z['T']=z.remaining_sec.clip(upper=h);z['E']=(z.terminated&(z.remaining_sec<=h)).astype(int)
                        base=dict(population=population,cohort=cohort,landmark_sec=landmark,horizon=horizon_name,population_subset=sample,**counts(z,h),probability=km_prob(z,h))
                        if sample=='eligible':rows.append(base);continue
                        for model in ['M3','M5']:
                            if len(z)<30 or z.patient_id.nunique()<8 or z.E.sum()<10:rows.append(dict(**base,model=model,status='unsupported'));continue
                            try:
                                c,_,_=fitted(z,MODELS[model],h);s=c.summary.loc['d10'];cols=['d10']+[v for v in MODELS[model] if v!='d10' and z[v].std()>1e-9];x=z[cols].to_numpy();t=z.remaining_sec.to_numpy();e=z.terminated.to_numpy(bool);codes=pd.factorize(z.cohort)[0];groups=patient_groups(z);bs=[]
                                for rep in range(300):
                                    ix,_=bootstrap_sample(groups,rep)
                                    try:bs.append(np.exp(Cox(x[ix],t[ix],e[ix],codes[ix],h).beta[0]))
                                    except (ValueError,np.linalg.LinAlgError) as exc:fail.append(dict(population=population,cohort=cohort,landmark=landmark,model=model,reason=str(exc)))
                                rows.append(dict(**base,model=model,status='fit',hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],bootstrap_lo=np.quantile(bs,.025),bootstrap_hi=np.quantile(bs,.975),valid=len(bs)))
                            except Exception as exc:rows.append(dict(**base,model=model,status=type(exc).__name__))
            print(population,landmark,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'landmark_associations.csv',index=False);pd.DataFrame(fail,columns=['population','cohort','landmark','model','reason']).to_csv(OUT/'landmark_bootstrap_failures_aggregate.csv',index=False)

if __name__=='__main__':main()
