"""Frozen index onset and history, with confirmed non-AF termination sensitivity."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,MODELS,counts,fitted,patient_groups,bootstrap_sample,km_prob
from fast_cox import Cox
from timelines import read_timelines,coalesce


def sustained(intervals,onset,landmark,confirmation):
    start=onset+landmark
    for i,(s,e,r) in enumerate(intervals):
        if e<=start:continue
        if r=='unknown':return max(0.,s-start),False,'unknown'
        if r=='nonAF':
            if e-s>=confirmation-1e-9:return max(0.,s-start),True,'confirmed_nonAF'
            if i==len(intervals)-1 or intervals[i+1][2]=='unknown':return max(0.,s-start),False,'unconfirmed_nonAF'
    return max(0.,intervals[-1][1]-start),False,'recording_end'


def build():
    path=Path('/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local/frozen_endpoints.parquet')
    if path.exists():return pd.read_parquet(path)
    timeline=read_timelines();records={(str(c),f'{c}:{r}'):coalesce(g) for (c,r),g in timeline.groupby(['cohort','record'])}
    original=pd.concat([reference('holter',False),reference('zenodo',False)],ignore_index=True);rows=[]
    for r in original.itertuples(index=False):
        seq=records[(r.cohort,r.recording_id)]
        for confirm in [0,10,30,60,120,300]:
            t,event,reason=sustained(seq,r.onset_sec,360,confirm)
            rows.append(dict(episode_id=r.episode_id,confirmation=confirm,remaining_sec=t,terminated=event,reason=reason))
    d=pd.DataFrame(rows);d.to_parquet(path,index=False);return d


def main():
    original=pd.concat([reference('holter',False),reference('zenodo',False)],ignore_index=True);ep=build();rows=[];errors=[]
    for population,d in [('Holter',original[original.cohort!='ZENODO']),('Vilnius',original[original.cohort=='ZENODO'])]:
        for threshold in [0,10,30,60,120,300]:
            z=d.drop(columns=['remaining_sec','terminated','T','E']).merge(ep[ep.confirmation==threshold],on='episode_id');z['T']=z.remaining_sec;z['E']=z.terminated.astype(int);z=z[z.d10.notna()].reset_index(drop=True)
            baseline=dict(population=population,confirmation_sec=threshold,**counts(z),km_60min=km_prob(z),total_observed_terminations=int(z.terminated.sum()),unconfirmed=int((z.reason=='unconfirmed_nonAF').sum()))
            for model in ['M3','M5']:
                try:
                    c,_,_=fitted(z,MODELS[model]);s=c.summary.loc['d10'];cols=['d10']+[v for v in MODELS[model] if v!='d10' and z[v].std()>1e-9];x=z[cols].to_numpy();t=z.remaining_sec.to_numpy();e=z.terminated.to_numpy(bool);code=pd.factorize(z.cohort)[0];groups=patient_groups(z);bs=[]
                    for rep in range(500):
                        ix,_=bootstrap_sample(groups,rep)
                        try:bs.append(np.exp(Cox(x[ix],t[ix],e[ix],code[ix]).beta[0]))
                        except (ValueError,np.linalg.LinAlgError) as exc:errors.append(dict(population=population,confirmation=threshold,model=model,reason=str(exc)))
                    rows.append(dict(**baseline,model=model,hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],bootstrap_lo=np.quantile(bs,.025),bootstrap_hi=np.quantile(bs,.975),valid=len(bs)))
                except Exception as exc:rows.append(dict(**baseline,model=model,status=str(exc)))
    pd.DataFrame(rows).to_csv(OUT/'sustained_termination_sensitivity.csv',index=False);pd.DataFrame(errors,columns=['population','confirmation','model','reason']).groupby(['population','confirmation','model','reason'],dropna=False).size().reset_index(name='failures').to_csv(OUT/'sustained_bootstrap_failures.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
