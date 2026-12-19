"""Matched short-window density with constant and window-specific burden/history."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import RISK,load,counts,fitted,patient_groups,bootstrap_sample
from fast_cox import Cox
from window_audit import prepare, PRIVATE


def main():
    outputs=[];contrasts=[]
    for population in ['Holter','ZENODO']:
        for coverage in ['strict100','coverage95','coverage99']:
            ref=load(RISK/f'riskset_W360_L6_H60_{coverage}.parquet');ref=ref[ref.cohort.ne('ZENODO') if population=='Holter' else ref.cohort.eq('ZENODO')];ref=ref[ref.d10.notna()].set_index('episode_id')
            for mins in [30,60,120,180,240,360,720,1440,2880]:
                path=RISK/f'riskset_W{mins}_L6_H60_{coverage}.parquet'
                if mins == 240:
                    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');threshold={'strict100':1.,'coverage99':.99,'coverage95':.95}[coverage];alt=prepare(raw[(raw.window_hours==4)&(raw.coverage>=threshold-1e-9)],'mixed')
                else:
                    if not path.exists():continue
                    alt=load(path)
                alt=alt[alt.cohort.ne('ZENODO') if population=='Holter' else alt.cohort.eq('ZENODO')];alt=alt[alt.d10.notna()].set_index('episode_id');ids=sorted(set(alt.index)&set(ref.index));a=alt.loc[ids].reset_index();b=ref.loc[ids].reset_index();assert np.allclose(a.remaining_sec,b.remaining_sec) and (a.terminated==b.terminated).all()
                for subgroup in ['all','multirun_both']:
                    mask=np.ones(len(a),bool) if subgroup=='all' else ((a.w6h_runs.to_numpy()>=2)&(b.w6h_runs.to_numpy()>=2));z=a.loc[mask].reset_index(drop=True);q=b.loc[mask].reset_index(drop=True)
                    if len(z)<30 or z.patient_id.nunique()<8 or z.terminated.sum()<10:
                        outputs.append(dict(population=population,coverage=coverage,window_min=mins,subset=subgroup,status='unsupported',**counts(z)));continue
                    z['b6']=q.b10;z['d6']=q.d10
                    for f in ['w6h_log_runs','w6h_log_recency','w6h_longest_share_fill','log_exact_last_dur']:
                        z[f+'_6']=q[f]
                    specifications={'A_alt_burden':['d10','b10'],'A_6h_burden':['d6','b6'],'B_common_burden':['d10','b6'],'C_both_burden':['d10','b10','b6'],'D_common_history':['d10','b6','w6h_log_runs_6','w6h_log_recency_6','w6h_longest_share_fill_6','log_exact_last_dur_6'],'E_joint':['d10','d6','b10','b6'],'F_prior_duration':['d10','b10','log_exact_last_dur']}
                    if mins==360:specifications={k:v for k,v in specifications.items() if k in ['A_alt_burden','A_6h_burden','F_prior_duration']}
                    for name,cols in specifications.items():
                        try:
                            c,_,_=fitted(z,cols);feature=cols[0];s=c.summary.loc[feature];outputs.append(dict(population=population,coverage=coverage,window_min=mins,subset=subgroup,specification=name,**counts(z),status='fit',feature=feature,hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],ceiling_alt=(z.w6h_density>=1-1e-8).mean(),ceiling_ref=(q.w6h_density>=1-1e-8).mean(),median_runs_alt=z.w6h_runs.median(),median_runs_ref=q.w6h_runs.median()))
                        except Exception as exc:outputs.append(dict(population=population,coverage=coverage,window_min=mins,subset=subgroup,specification=name,status=type(exc).__name__,**counts(z)))
                    if mins!=360:
                        x=z[['d10','b10']].to_numpy();y=q[['d10','b10']].to_numpy();t=z.remaining_sec.to_numpy();e=z.terminated.to_numpy(bool);code=pd.factorize(z.cohort)[0];groups=patient_groups(z)
                        try:
                            point=Cox(x,t,e,code).beta[0]-Cox(y,t,e,code).beta[0];samples=[]
                            for rep in range(500):
                                ix,_=bootstrap_sample(groups,rep)
                                try:samples.append(Cox(x[ix],t[ix],e[ix],code[ix]).beta[0]-Cox(y[ix],t[ix],e[ix],code[ix]).beta[0])
                                except (ValueError,np.linalg.LinAlgError):continue
                            contrasts.append(dict(population=population,coverage=coverage,window_min=mins,subset=subgroup,**counts(z),coefficient_difference=point,lo=np.quantile(samples,.025),hi=np.quantile(samples,.975),valid=len(samples)))
                        except (ValueError,np.linalg.LinAlgError) as exc:contrasts.append(dict(population=population,coverage=coverage,window_min=mins,subset=subgroup,status=str(exc),**counts(z)))
                print(population,coverage,mins,flush=True)
    pd.DataFrame(outputs).to_csv(OUT/'matched_history_window_models.csv',index=False);pd.DataFrame(contrasts).to_csv(OUT/'matched_history_window_contrasts.csv',index=False)

if __name__=='__main__':main()
