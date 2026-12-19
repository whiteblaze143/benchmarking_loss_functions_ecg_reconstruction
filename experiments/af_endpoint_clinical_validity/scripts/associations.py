"""Matched density associations and descriptive within/between decomposition."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import patient_groups,bootstrap_sample
from fast_cox import Cox


def fit_data(d,kind):
    if kind=='density_burden':x=d[['d10','b10']].to_numpy();names=['d10','b10']
    else:
        z=d.copy()
        for v in ['d10','b10']:
            z[v+'_mean']=z.groupby('patient_id')[v].transform('mean');z[v+'_within']=z[v]-z[v+'_mean']
        names=['d10_mean','d10_within','b10_mean','b10_within'];x=z[names].to_numpy()
    t=d.remaining_sec.to_numpy();e=d.terminated.to_numpy(bool);codes=pd.factorize(d.cohort)[0]
    return x,t,e,codes,names


def main():
    rows=[];contrasts=[];summaries=[]
    for pop in ['Holter','Vilnius']:
        raw={}
        for definition in ['transition','sustained30','reconstructed30']:
            d=pd.read_parquet(PRIVATE/('matched_'+definition+'.parquet'));d=d[d.cohort.ne('ZENODO') if pop=='Holter' else d.cohort.eq('ZENODO')].reset_index(drop=True);raw[definition]=d
        a,b,c=[raw[k] for k in ['transition','sustained30','reconstructed30']]
        assert (a.episode_id==b.episode_id).all() and np.array_equal(a.onset_sec,c.onset_sec) and np.array_equal(b.remaining_sec,c.remaining_sec) and np.array_equal(b.terminated,c.terminated)
        changed=(a.remaining_sec!=b.remaining_sec)|(a.terminated!=b.terminated);per=a.groupby('patient_id').d10.agg(['count','std'])
        summaries.append(dict(population=pop,episodes=len(a),patients=a.patient_id.nunique(),endpoint_changed=int(changed.sum()),history_density_changed=int((abs(a.d10-c.d10)>1e-8).sum()),history_burden_changed=int((abs(a.b10-c.b10)>1e-8).sum()),median_density_delta=float((c.d10-a.d10).median()/10),informative_density_patients=int(((per['count']>=2)&(per['std']>1e-8)).sum())))
        groups=patient_groups(a);all_samples={};points={}
        for definition,d in raw.items():
            for kind in ['density_burden','within_between']:
                x,t,e,code,names=fit_data(d,kind);fit=Cox(x,t,e,code);bs=[]
                for rep in range(500):
                    ix,_=bootstrap_sample(groups,rep)
                    try:bs.append(Cox(x[ix],t[ix],e[ix],code[ix]).beta)
                    except (ValueError,np.linalg.LinAlgError):pass
                vals=np.asarray(bs)
                for j,name in enumerate(names):
                    if name not in ['d10','d10_mean','d10_within']:continue
                    rows.append(dict(population=pop,definition=definition,analysis=kind,feature=name,episodes=len(d),patients=d.patient_id.nunique(),events=int(e.sum()),hr=float(np.exp(fit.beta[j])),lo=float(np.exp(np.quantile(vals[:,j],.025))),hi=float(np.exp(np.quantile(vals[:,j],.975))),valid=len(vals)))
                if kind=='density_burden':
                    # Identical replicate ordering matters for paired contrasts; refit each pair below.
                    points[definition]=fit.beta[0]
        for first,second in [('transition','sustained30'),('sustained30','reconstructed30')]:
            x,t,e,code,_=fit_data(raw[first],'density_burden');y,u,v,code2,_=fit_data(raw[second],'density_burden');assert np.array_equal(code,code2);bs=[]
            for rep in range(500):
                ix,_=bootstrap_sample(groups,rep)
                try:bs.append(Cox(y[ix],u[ix],v[ix],code[ix]).beta[0]-Cox(x[ix],t[ix],e[ix],code[ix]).beta[0])
                except (ValueError,np.linalg.LinAlgError):pass
            contrasts.append(dict(population=pop,first=first,second=second,episodes=len(a),patients=a.patient_id.nunique(),log_hr_difference=points[second]-points[first],lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),valid=len(bs)))
        print(pop,'done',flush=True)
    pd.DataFrame(rows).to_csv(BASE/'results/matched_associations.csv',index=False);pd.DataFrame(contrasts).to_csv(BASE/'results/matched_paired_contrasts.csv',index=False);pd.DataFrame(summaries).to_csv(BASE/'results/matched_measurement_changes.csv',index=False)
if __name__=='__main__':main()
