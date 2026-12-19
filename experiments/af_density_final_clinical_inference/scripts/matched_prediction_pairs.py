"""Matched window increments with repeated grouped validation and patient refitting."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from common import *
from prediction_final import prep,predict,PAIRS,MODELS_P,torch


def setup():
    global frames,groups
    a=prep(load(RISK/'riskset_W1440_L6_H60_coverage95.parquet').query("cohort=='ZENODO'"));b=prep(load(RISK/'riskset_W360_L6_H60_coverage95.parquet').query("cohort=='ZENODO'"));ids=sorted(set(a.loc[a.d10.notna(),'episode_id'])&set(b.loc[b.d10.notna(),'episode_id']))
    a=a.set_index('episode_id').loc[ids].reset_index();b=b.set_index('episode_id').loc[ids].reset_index();assert len(a)==138 and np.array_equal(a.patient_id,b.patient_id);frames=[b,a];groups=patient_groups(a)


def crossval(model,indices,seed):
    datasets=[d.iloc[indices].reset_index(drop=True) for d in frames];pts=datasets[0].patient_id.unique();rng=np.random.default_rng(seed);rng.shuffle(pts)
    if len(pts)<5:raise ValueError('fewer than five unique sampled patients')
    foldmap={p:i%5 for i,p in enumerate(pts)};fold=datasets[0].patient_id.map(foldmap).to_numpy();predictions=[]
    for d in datasets:
        p={arm:np.full(len(d),np.nan) for arm in ['P1','P2','P3','P4','P5','P6']}
        for k in range(5):
            tr=d[fold!=k];te=d[fold==k];values=predict(model,tr,te,p)
            for arm,val in values.items():p[arm][fold==k]=val
        predictions.append(p)
    return datasets,predictions


def metrics_delta(datasets,predictions,idx=None):
    results=[]
    for d,p in zip(datasets,predictions):
        if idx is not None:d=d.iloc[idx];p={k:v[idx] for k,v in p.items()}
        results.append(np.array([score(d,p[b])-score(d,p[a]) for a,b in PAIRS]))
    return np.asarray([*results,results[1]-results[0]])


def initialize_refit(model):
    global current_model
    current_model=model
    torch.set_num_threads(1)
    setup()


def refit(rep):
    idx,_=bootstrap_sample(groups,rep)
    try:return metrics_delta(*crossval(current_model,idx,SEED+rep)),None
    except Exception as exc:
        print('Matched refit failure',rep,type(exc).__name__,str(exc)[:200],flush=True)
        return np.full((3,4,2),np.nan),type(exc).__name__


def rows(model,kind,point,draws,requested):
    values=[]
    for i,w in enumerate(['6h','24h','24h_minus_6h']):
        for j,(a,b) in enumerate(PAIRS):
            for k,metric in enumerate(['auroc','brier']):
                x=draws[:,i,j,k];values.append(dict(model=model,comparison=w,bootstrap=kind,contrast=f'{b}_minus_{a}',metric=metric,estimate=point[i,j,k],lo=np.nanquantile(x,.025),hi=np.nanquantile(x,.975),valid=np.isfinite(x).sum(),requested=requested,episodes=138,patients=13))
    return values


def main(model,draws,workers,reuse_fixed=False):
    global current_model
    setup();current_model=model;torch.set_num_threads(1);idx=np.arange(138)
    if reuse_fixed:
        fixed=pd.read_csv(OUT/f'matched_window_incremental_{model}.csv');fixed=fixed[fixed.bootstrap=='fixed_prediction_five_repeats']
        assert len(fixed)==24 and (fixed.valid==1000).all()
        output=fixed.to_dict('records')
        point=np.array([[[fixed[(fixed.comparison==w)&(fixed.contrast==f'{b}_minus_{a}')&(fixed.metric==metric)].estimate.iloc[0] for metric in ['auroc','brier']] for a,b in PAIRS] for w in ['6h','24h','24h_minus_6h']])
    else:
        reps=[crossval(model,idx,SEED+r) for r in range(5)]
        point=np.mean([metrics_delta(*r) for r in reps],axis=0)
        fixed=np.asarray([np.mean([metrics_delta(*r,idx=bootstrap_sample(groups,rep)[0]) for r in reps],axis=0) for rep in range(1000)])
        output=rows(model,'fixed_prediction_five_repeats',point,fixed,1000)
    failures={};array=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=initialize_refit,initargs=(model,)) as pool:
        for i,(v,reason) in enumerate(pool.map(refit,range(draws),chunksize=2)):
            array.append(v)
            if reason:failures[reason]=failures.get(reason,0)+1
            if (i+1)%50==0:print(model,'matched refits',i+1,'of',draws,flush=True)
    output+=rows(model,'complete_refit_grouped_split',point,np.asarray(array),draws);pd.DataFrame(output).to_csv(OUT/f'matched_window_incremental_{model}.csv',index=False)
    pd.DataFrame([dict(model=model,reason=r,count=n) for r,n in failures.items()],columns=['model','reason','count']).to_csv(OUT/f'matched_window_refit_failures_{model}.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=MODELS_P);p.add_argument('--draws',type=int,default=200);p.add_argument('--workers',type=int,default=1);p.add_argument('--reuse-fixed',action='store_true');a=p.parse_args();main(a.model,a.draws,a.workers,a.reuse_fixed)
