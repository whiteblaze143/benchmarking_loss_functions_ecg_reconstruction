"""Patient-disjoint locked survival models, paired metrics and refitting uncertainty."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from common import *
from analyze import metrics
from common_survival import LOCKED_ARMS, fit_model_state, predict_model_state

MODELS_P=['M03_RegDiscreteLogit','M17_LogisticHazard']
ARMS={f'P{i}':list(v) for i,v in enumerate(LOCKED_ARMS.values(),1)}
ARMS['P7']=['log_exact_last_dur','has_prior_af'];ARMS['P8']=ARMS['P7']+['f4_n_prior_resolved_60m','f4_n_prior_term_60m','f4_n_prior_nonterm_60m','eb_prior_prob_60m'];ARMS['P0']=[]
# Locked P1–P6 arms use the zero-burden indicator alongside the density fill.
# In the strict reference all undefined density is zero-burden history.
PAIRS=[('P1','P2'),('P3','P4'),('P5','P6'),('P3','P5')]


def prep(data):
    d=data.copy().reset_index(drop=True);d['density_defined_indicator']=d.w6h_density.notna().astype(float);return d


def predict(model,train,test,arms):
    assert set(train.patient_id).isdisjoint(test.patient_id)
    outcomes={}
    for arm in arms:
        kind='M00_KaplanMeier' if arm=='P0' else model
        state=fit_model_state(kind,train,ARMS[arm],seed=2026,device='cpu',horizon=3600)
        p,_=predict_model_state(state,test)
        outcomes[arm]=p
    return outcomes


def summarize(data,p):
    _,y,w=metrics.corrected_ipcw_B_numpy(data.remaining_sec.to_numpy(float),data.terminated.to_numpy(int),3600)
    auc,b,_=metrics.fast_weighted_auroc_and_briers(y,w,p);cal=metrics.eval_cal(y,w,p)
    absolute=np.sum(w*np.abs(p-y))/len(data)
    return dict(auroc=auc,brier=b,calibration_intercept=cal['cal_logit_int'],calibration_slope=cal['cal_slope'],ipcw_absolute_error=absolute,mean_probability=p.mean(),observed_km=km_prob(data))


def folds(holter,zenodo):
    for c in COHORTS:yield 'Holter_LOCO',c,holter[holter.cohort!=c].reset_index(drop=True),holter[holter.cohort==c].reset_index(drop=True)
    yield 'Vilnius_external','ZENODO',holter,zenodo


def contrasts(test,preds,rep):
    offset={c:i*100000 for i,c in enumerate([*COHORTS,"ZENODO"])}[test.cohort.iloc[0]]
    ix,_=bootstrap_sample(patient_groups(test),rep+offset);z=test.iloc[ix]
    return np.array([score(z,preds[b][ix])-score(z,preds[a][ix]) for a,b in PAIRS])


def points():
    rows=[];deltas=[];cal=[]
    for population,defined in [('eligible',False),('defined',True)]:
        h=prep(reference('holter',defined));z=prep(reference('zenodo',defined))
        for model in MODELS_P:
            fold_draws=[];fold_deltas=[]
            for dataset,c,tr,te in folds(h,z):
                p=predict(model,tr,te,ARMS)
                for arm,pred in p.items():
                    rows.append(dict(population=population,validation=dataset,cohort=c,model=model,arm=arm,**counts(te),**summarize(te,pred)))
                    _,y,w=metrics.corrected_ipcw_B_numpy(te.remaining_sec.to_numpy(float),te.terminated.to_numpy(int),3600)
                    for k in range(5):
                        mask=(pred>=k/5)&(pred<(k+1)/5 if k<4 else pred<=1)
                        if mask.any():cal.append(dict(population=population,validation=dataset,cohort=c,model=model,arm=arm,bin=k,episodes=mask.sum(),patients=te.loc[mask,'patient_id'].nunique(),predicted_mean=pred[mask].mean(),observed_ipcw=(w[mask]*y[mask]).sum()/w[mask].sum() if w[mask].sum()>0 else np.nan))
                point=np.array([score(te,p[b])-score(te,p[a]) for a,b in PAIRS]);bs=np.array([contrasts(te,p,rep) for rep in range(1000)])
                if dataset=='Holter_LOCO':fold_draws.append(bs);fold_deltas.append(point)
                deltas+=delta_rows(population,dataset,c,model,'fixed_prediction',point,bs,1000)
            macro=np.mean(fold_deltas,axis=0);bs=np.mean(fold_draws,axis=0);deltas+=delta_rows(population,'Holter_LOCO','macro',model,'fixed_prediction',macro,bs,1000)
            print('point prediction',population,model,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'prediction_comparisons.csv',index=False);pd.DataFrame(deltas).to_csv(OUT/'paired_incremental_metrics_fixed.csv',index=False);pd.DataFrame(cal).to_csv(OUT/'calibration_summary.csv',index=False)


def delta_rows(pop,dataset,cohort,model,level,point,arr,requested):
    rows=[]
    for i,(a,b) in enumerate(PAIRS):
        for j,metric in enumerate(['auroc','brier']):
            values=arr[:,i,j]
            rows.append(dict(population=pop,validation=dataset,cohort=cohort,model=model,bootstrap=level,contrast=f'{b}_minus_{a}',metric=metric,delta=point[i,j],lo=np.nanquantile(values,.025),hi=np.nanquantile(values,.975),valid=np.isfinite(values).sum(),requested=requested))
    return rows


def refit_worker(rep):
    torch.set_num_threads(1)
    responses=[]
    for h,z,g_h,g_z in refit_data:
        hi,_=bootstrap_sample(g_h,rep);zi,_=bootstrap_sample(g_z,rep+100000)
        h=h.iloc[hi].reset_index(drop=True);z=z.iloc[zi].reset_index(drop=True)
        pieces=[]
        for dataset,c,tr,te in folds(h,z):
            try:
                p=predict(refit_model,tr,te,list(ARMS)[:6]);pieces.append(np.array([score(te,p[b])-score(te,p[a]) for a,b in PAIRS]))
            except Exception:pieces.append(np.full((4,2),np.nan))
        responses.extend([np.mean(pieces[:3],axis=0),pieces[3]])
    return np.asarray(responses)


def refits(model,draws,workers):
    global refit_data,refit_model
    refit_model=model;refit_data=[]
    for defined in [False,True]:
        h=prep(reference('holter',defined));z=prep(reference('zenodo',defined));refit_data.append((h,z,patient_groups(h),patient_groups(z)))
    fixed=pd.read_csv(OUT/'paired_incremental_metrics_fixed.csv');rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches=[]
        for i,result in enumerate(pool.map(refit_worker,range(draws),chunksize=2)):
            batches.append(result)
            if (i+1)%50==0:print(model,'refits',i+1,'of',draws,flush=True)
    arr=np.asarray(batches)
    for j,(pop,dataset,c) in enumerate(product(['eligible','defined'],['Holter_LOCO','Vilnius_external'],['macro'])):
        c='macro' if dataset=='Holter_LOCO' else 'ZENODO';q=fixed[(fixed.population==pop)&(fixed.validation==dataset)&(fixed.cohort==c)&(fixed.model==model)];p=np.array([[q[(q.contrast==f'{b}_minus_{a}')&(q.metric==metric)].delta.iloc[0] for metric in ['auroc','brier']] for a,b in PAIRS])
        rows+=delta_rows(pop,dataset,c,model,'complete_refit',p,arr[:,j],draws)
    pd.DataFrame(rows).to_csv(OUT/f'paired_refit_{model}.csv',index=False)


def matched_windows():
    a=prep(load(RISK/'riskset_W1440_L6_H60_coverage95.parquet').query("cohort=='ZENODO'"));b=prep(load(RISK/'riskset_W360_L6_H60_coverage95.parquet').query("cohort=='ZENODO'"))
    ids=sorted(set(a.loc[a.d10.notna(),'episode_id'])&set(b.loc[b.d10.notna(),'episode_id']));a=a.set_index('episode_id').loc[ids].reset_index();b=b.set_index('episode_id').loc[ids].reset_index()
    assert np.array_equal(a.patient_id,b.patient_id) and np.array_equal(a.remaining_sec,b.remaining_sec)
    rows=[];delta=[];rng=np.random.default_rng(SEED)
    for model in MODELS_P:
        all_predictions=[]
        for repeat in range(5):
            pts=a.patient_id.unique().copy();rng.shuffle(pts);foldmap={p:i%5 for i,p in enumerate(pts)};fold=a.patient_id.map(foldmap).to_numpy();preds=[]
            for window,d in [(6,b),(24,a)]:
                p={arm:np.full(len(d),np.nan) for arm in ['P1','P2','P3','P4','P5','P6']}
                for k in range(5):
                    tr=d.iloc[np.where(fold!=k)[0]];te=d.iloc[np.where(fold==k)[0]];result=predict(model,tr,te,p)
                    for arm,val in result.items():p[arm][fold==k]=val
                for arm,values in p.items():rows.append(dict(window_hours=window,repeat=repeat,model=model,arm=arm,**counts(d),**summarize(d,values)))
                preds.append(p)
            all_predictions.append(preds)
        for arm in ['P1','P2','P3','P4','P5','P6']:
            diffs=np.array([score(a,p[1][arm])-score(a,p[0][arm]) for p in all_predictions]);draw=[]
            for rep in range(1000):
                ix,_=bootstrap_sample(patient_groups(a),rep);d=a.iloc[ix];draw.append(np.mean([score(d,p[1][arm][ix])-score(d,p[0][arm][ix]) for p in all_predictions],axis=0))
            boot=np.array(draw)
            for j,metric in enumerate(['auroc','brier']):delta.append(dict(model=model,arm=arm,metric=metric,delta_24minus6=diffs[:,j].mean(),lo=np.nanquantile(boot[:,j],.025),hi=np.nanquantile(boot[:,j],.975),valid=np.isfinite(boot[:,j]).sum(),**counts(a)))
    pd.DataFrame(rows).to_csv(OUT/'matched_window_prediction.csv',index=False);pd.DataFrame(delta).to_csv(OUT/'matched_window_prediction_contrasts.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1);parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['points','refit','windows']);parser.add_argument('--model',default=MODELS_P[0]);parser.add_argument('--draws',type=int,default=1000);parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    if args.mode=='points':points();matched_windows()
    elif args.mode=='refit':refits(args.model,args.draws,args.workers)
    else:matched_windows()
