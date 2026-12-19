"""Paired complete patient-bootstrap refits for absolute termination probability."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from common import OUT, HORIZONS, MODELS, reference, patient_groups, bootstrap_sample
from fast_cox import Cox


GRID = np.linspace(.2, 1, 17)
MODELS_USED = ('M3', 'M5')
TARGETS = ('original', 'resampled')


def prepare(data):
    density = data.w6h_density.to_numpy()
    quartiles = np.quantile(density, [.25, .75]); deciles = np.quantile(density, [.1, .9])
    pairs = {'0.50_to_0.90': (.5, .9), '0.25_to_0.75': (.25, .75),
             'quartiles': tuple(quartiles), 'deciles': tuple(deciles)}
    vals = np.unique(np.r_[GRID, np.ravel(list(pairs.values()))])
    codes = pd.factorize(data.cohort)[0]
    matrices = {m: data[['d10']+[v for v in MODELS[m] if v != 'd10' and data[v].std() > 1e-9]].to_numpy() for m in MODELS_USED}
    strata = pd.DataFrame({'burden':pd.cut(data.w6h_burden,[0,.25,.5,.75,1.01],include_lowest=True),
                           'count':pd.cut(data.w6h_log_runs,[-.001,np.log1p(1)+1e-7,np.log1p(2)+1e-7,np.log1p(4)+1e-7,np.inf],include_lowest=True),
                           'share':pd.cut(data.w6h_longest_share_fill,[0,.5,.75,.99,1.001],include_lowest=True),
                           'duration':pd.qcut(data.log_exact_last_dur,4,duplicates='drop'),
                           'recency':pd.qcut(data.w6h_log_recency,4,duplicates='drop')})
    support, rows = {}, []
    for label, (lo, hi) in pairs.items():
        for mode, groupcols in [('burden',['burden']),('burden_count',['burden','count']),('burden_count_share',['burden','count','share']),('full_history',['burden','count','share','duration','recency'])]:
            temp = strata.join(data[['w6h_density','patient_id']]); g = temp.groupby(groupcols, observed=True).w6h_density
            low, high = g.transform('min'),g.transform('max')
            supportmask = ((low <= lo) & (high >= hi)).to_numpy()
            rows.append(dict(contrast=label,lower=lo,upper=hi,strata=mode,episodes=len(data),patients=data.patient_id.nunique(),supported_episodes=int(supportmask.sum()),supported_patients=data.loc[supportmask,'patient_id'].nunique(),extrapolated_fraction=1-supportmask.mean(),near_lower_patients=data.loc[np.abs(density-lo)<=.05,'patient_id'].nunique(),near_upper_patients=data.loc[np.abs(density-hi)<=.05,'patient_id'].nunique()))
            if mode=='burden_count_share':
                # For x up to the longest AF run, the shortest interval has length x.
                # Its contribution to normalized density is (longest AF / total AF)^2.
                feasible=(data.w6h_longest_share_fill.to_numpy()**2 <= lo+1e-9)
                combined=supportmask&feasible
                rows.append(dict(contrast=label,lower=lo,upper=hi,strata='burden_count_share_and_exact_bound',episodes=len(data),patients=data.patient_id.nunique(),supported_episodes=int(combined.sum()),supported_patients=data.loc[combined,'patient_id'].nunique(),extrapolated_fraction=1-combined.mean(),near_lower_patients=data.loc[np.abs(density-lo)<=.05,'patient_id'].nunique(),near_upper_patients=data.loc[np.abs(density-hi)<=.05,'patient_id'].nunique()))
                rows.append(dict(contrast=label,lower=lo,upper=hi,strata='exact_longest_share_bound',episodes=len(data),patients=data.patient_id.nunique(),supported_episodes=int(feasible.sum()),supported_patients=data.loc[feasible,'patient_id'].nunique(),extrapolated_fraction=1-feasible.mean()))
                support[label]=combined
    # A single preceding run implies density=1, regardless of placement.
    exact_one=data.w6h_log_runs.between(np.log1p(1)-1e-7,np.log1p(1)+1e-7)
    for label,(lo,hi) in pairs.items():
        rows.append(dict(contrast=label,lower=lo,upper=hi,strata='one_run_mathematical',episodes=len(data),patients=data.patient_id.nunique(),supported_episodes=int((~exact_one).sum()),supported_patients=data.loc[~exact_one,'patient_id'].nunique(),extrapolated_fraction=exact_one.mean()))
    return matrices, codes, pairs, vals, support, rows


def contrast_values(fit, x, strata, times, pairs, values, support, target):
    prob = fit.standardized(x, strata, times, 10*values)
    result = []
    for h_index in range(len(times)):
        for label,(lo,hi) in pairs.items():
            p0,p1 = prob[h_index,np.searchsorted(values,[lo,hi])]
            result.extend((p1-p0,p1/p0 if p0>0 else np.nan))
            mask = support[label][target]
            if mask.any():
                pp=fit.standardized(x[mask],strata[mask],[times[h_index]],[10*lo,10*hi])[0]
                result.extend((pp[1]-pp[0],pp[1]/pp[0] if pp[0]>0 else np.nan))
            else:result.extend((np.nan,np.nan))
        valid=x[:,0]<=9+1e-9
        before=x[valid]; after=before.copy();after[:,0]+=1
        if valid.any():
            pp0=1-fit.survival(before,strata[valid],[times[h_index]]).mean()
            pp1=1-fit.survival(after,strata[valid],[times[h_index]]).mean()
            result.extend((pp1-pp0,pp1/pp0 if pp0>0 else np.nan))
        else: result.extend((np.nan,np.nan))
    return prob.ravel(), np.asarray(result)


def setup(pop):
    global data, matrices, codes, pairs, values, support, support_rows, groups, times, events, specs, curve_keys, contrast_keys
    data=reference(pop); matrices,codes,pairs,values,support,support_rows=prepare(data)
    groups=patient_groups(data);times=data.remaining_sec.to_numpy();events=data.terminated.to_numpy(bool)
    specs=[(m,cap) for m in MODELS_USED for cap in [None,*HORIZONS]]
    curve_keys=[];contrast_keys=[]
    for model,cap in specs:
        horizons=HORIZONS if cap is None else [cap]
        for target in TARGETS:
            for hour in horizons:
                for value in values:curve_keys.append((model,cap or 'full',hour,target,value))
                for label in pairs:
                    for scope in ['all','within_support']:
                        for metric in ['difference','ratio']:contrast_keys.append((model,cap or 'full',hour,target,label,scope,metric))
                for metric in ['difference','ratio']:contrast_keys.append((model,cap or 'full',hour,target,'per_0.10','observed_start_le_0.90',metric))


def worker(rep):
    if rep<0: sample=np.arange(len(data)); clusters=sample
    else:sample,clusters=bootstrap_sample(groups,rep)
    curve=[];contrast=[];fail=[]
    for model,cap in specs:
        horizons=HORIZONS if cap is None else [cap]
        try:
            # Duplicated patient clusters remain distinct in the resampling representation.
            # Unweighted partial likelihood does not consume the cluster identifier.
            fit=Cox(matrices[model][sample],times[sample],events[sample],codes[sample],cap)
            for target in [np.arange(len(data)),sample]:
                p,c=contrast_values(fit,matrices[model][target],codes[target],horizons,pairs,values,support,target)
                curve.extend(p);contrast.extend(c)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            fail.append((model,cap or 'full',str(exc)))
            curve.extend([np.nan]*(2*len(horizons)*len(values)))
            contrast.extend([np.nan]*(2*len(horizons)*(4*len(pairs)+2)))
    return np.array(curve),np.array(contrast),fail


def summarize(point, array, keys, columns, population, filename, draws):
    valid=np.isfinite(array).sum(axis=0)
    lo,hi=np.nanquantile(array,[.025,.975],axis=0)
    frame=pd.DataFrame(keys,columns=columns)
    frame.insert(0,'population',population)
    frame['estimate']=point;frame['lo']=lo;frame['hi']=hi;frame['valid']=valid;frame['requested']=draws
    frame.to_csv(OUT/f'{population}_{filename}.csv',index=False)
    return frame


def main(pop,draws,workers):
    setup(pop)
    point_curve,point_contrast,fail=worker(-1)
    if fail:raise RuntimeError(f'Point fits failed: {fail}')
    print(pop,'all point fits completed',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        curves=[];contrasts=[];failures=Counter()
        for i,(curve,contrast,failed) in enumerate(pool.map(worker,range(draws),chunksize=5)):
            curves.append(curve);contrasts.append(contrast);failures.update(failed)
            if (i+1)%100==0:print(pop,i+1,'of',draws,flush=True)
    cv=np.asarray(curves);cp=np.asarray(contrasts)
    summarize(point_curve,cv,curve_keys,['model','fit_cap_sec','horizon_sec','target','density'],pop,'standardized_probabilities',draws)
    f=summarize(point_contrast,cp,contrast_keys,['model','fit_cap_sec','horizon_sec','target','contrast','support_scope','metric'],pop,'paired_probability_contrasts',draws)
    # Compare history-adjusted and burden-adjusted probability differences on the identical draws.
    index={key:i for i,key in enumerate(contrast_keys)}
    paired_models=[]
    for key,i in index.items():
        m,cap,h,target,label,scope,metric=key
        if m!='M3' or metric!='difference':continue
        j=index[('M5',cap,h,target,label,scope,metric)]
        diff=cp[:,j]-cp[:,i]
        paired_models.append(dict(population=pop,fit_cap_sec=cap,horizon_sec=h,target=target,contrast=label,support_scope=scope,estimate=point_contrast[j]-point_contrast[i],lo=np.nanquantile(diff,.025),hi=np.nanquantile(diff,.975),valid=np.isfinite(diff).sum(),requested=draws))
    pd.DataFrame(paired_models).to_csv(OUT/f'{pop}_paired_model_probability_differences.csv',index=False)
    pd.DataFrame(support_rows).assign(population=pop).to_csv(OUT/f'{pop}_standardization_support.csv',index=False)
    pd.DataFrame([dict(population=pop,model=m,fit_cap_sec=h,failure=reason,count=n) for (m,h,reason),n in failures.items()],columns=['population','model','fit_cap_sec','failure','count']).to_csv(OUT/f'{pop}_probability_bootstrap_failures.csv',index=False)
    hist=[]
    for i,row in f.iterrows():
        if row.contrast=='0.50_to_0.90' and row.metric=='difference' and row.fit_cap_sec=='full' and row.horizon_sec in [3240,3600]:
            vals=cp[:,i]; vals=vals[np.isfinite(vals)]
            if len(vals):
                n,edges=np.histogram(vals,bins=30)
                hist.extend(dict(**row[['population','model','fit_cap_sec','horizon_sec','target','support_scope']].to_dict(),bin_low=lo,bin_high=hi,count=int(c)) for c,lo,hi in zip(n,edges,edges[1:]))
    pd.DataFrame(hist).to_csv(OUT/f'{pop}_paired_difference_histograms.csv',index=False)
    pd.DataFrame([dict(population=pop,horizon_sec=h,episodes=len(data),patients=data.patient_id.nunique(),still_observed_at_horizon=int((times>=h).sum()),known_event_or_control=int((events|(times>=h)).sum()),observed_events_before_horizon=int((events&(times<=h)).sum())) for h in HORIZONS]).to_csv(OUT/f'{pop}_probability_followup_support.csv',index=False)
    print(pop,'completed',draws,'replicates',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--population',choices=['holter','zenodo'],required=True);parser.add_argument('--draws',type=int,default=2000);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();main(args.population,args.draws,args.workers)
