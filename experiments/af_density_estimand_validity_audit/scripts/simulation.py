"""Patient-heterogeneous alternating rhythms with null and aggregation-dependent alternatives."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from fast_cox import Cox
sys.path.insert(0,str(ROOT/'experiments/af_density_termination'))
from density_fast import exact_density


def simulate(task):
    effect,rep=task;rng=np.random.default_rng(np.random.SeedSequence([20261219,rep,int(effect*100)]));records=[]
    for patient in range(110):
        propensity=rng.normal();monitor=float(rng.uniform(24,72)*3600);time=0.;prior=[];previous_duration=0.
        while time<monitor:
            gap_center=28800 if rng.random()<.05 else 1800
            time+=float(np.clip(rng.lognormal(np.log(gap_center)-.40*propensity,.85),30,172800));onset=time
            if time>=monitor:break
            w0=onset-21600;historical=[(max(a,w0)-w0,min(b,onset)-w0) for a,b in prior if b>w0 and a<onset] if w0>=0 else []
            af=sum(b-a for a,b in historical);burden=af/21600;density=exact_density(historical,21600) if 0<af<21600 else np.nan
            signal=(density-.5) if np.isfinite(density) else 0.;log_duration=np.log(900)+.55*propensity+.22*np.log1p(previous_duration/600)+effect*signal
            duration=float(np.clip(rng.lognormal(log_duration,.9),5,36000));end=min(onset+duration,monitor);terminated=onset+duration<monitor
            if w0>=0 and end-onset>360:
                records.append(dict(patient_id=patient,cohort=patient%3,remaining_sec=end-onset-360,terminated=terminated,burden=burden,density=density,runs=len(historical),longest=max((b-a for a,b in historical),default=0)/af if af>0 else 0,prior_duration=previous_duration))
            prior.append((onset,end));previous_duration=duration;time=end
    d=pd.DataFrame(records);defined=d[d.density.notna()].copy();defined['d10']=10*defined.density;defined['b10']=10*defined.burden;defined['n']=np.log1p(defined.runs);defined['prior']=np.log1p(defined.prior_duration);defined['mean']=defined.groupby('patient_id').d10.transform('mean');defined['within']=defined.d10-defined['mean'];defined['bmean']=defined.groupby('patient_id').b10.transform('mean');defined['bwithin']=defined.b10-defined.bmean
    results=dict(effect=effect,replicate=rep,episodes=len(d),patients=d.patient_id.nunique(),defined=len(defined),zero=len(d)-len(defined))
    for label,cols,data in [('burden_adjusted',['d10','b10'],defined),('history_adjusted',['d10','b10','n','longest','prior'],defined),('between_within',['mean','within','bmean','bwithin'],defined)]:
        try:
            fit=Cox(data[cols].to_numpy(),data.remaining_sec.to_numpy(),data.terminated.to_numpy(bool),data.cohort.to_numpy());
            for col,beta in zip(cols,fit.beta):results[label+'_'+col]=float(np.exp(beta))
        except (ValueError,np.linalg.LinAlgError):results[label+'_failed']=1
    for label,subset in [('no_af',d[d.burden==0]),('positive',d[d.burden>0])]:
        results[label+'_event_fraction']=float(((subset.terminated)&(subset.remaining_sec<=3600)).mean())
    return results


def main():
    jobs=[(e,r) for e in [0.,.8] for r in range(100)]
    with ProcessPoolExecutor(max_workers=4) as pool: rows=list(pool.map(simulate,jobs,chunksize=2))
    d=pd.DataFrame(rows);out=[]
    for effect,g in d.groupby('effect'):
        for col in [c for c in d if c.endswith('_d10') or c.endswith('_mean') or c.endswith('_within') or c.endswith('_event_fraction')]:
            x=g[col].dropna();out.append(dict(effect=effect,metric=col,simulations=len(g),valid=len(x),median=x.median(),q025=x.quantile(.025),q975=x.quantile(.975)))
    pd.DataFrame(out).to_csv(BASE/'results/simulation_summary.csv',index=False);print('Simulation completed',len(d),flush=True)

if __name__=='__main__':main()
