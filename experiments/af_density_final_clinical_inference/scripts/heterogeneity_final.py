"""Within/between, patient influence, duration-dependent frailty and sensitivity."""
from scipy.optimize import minimize
from scipy.special import gammaln
from common import *
from fast_cox import Cox
from selection_adjustment import history_terms, CHARACTERISTICS, T


def hr_row(d,label,cols,**extra):
    if not supported(d,5):return [dict(analysis=label,status='unsupported',**extra,**counts(d))]
    try:
        fit,_,_=fitted(d,cols);return [dict(analysis=label,status='fit',**extra,**r) for r in estimates(fit,label,d)]
    except Exception as exc:return [dict(analysis=label,status=type(exc).__name__,**extra,**counts(d))]


def weighted_fit(d,cols):
    from lifelines import CoxPHFitter
    z=d.copy();z['weight']=1/z.groupby('patient_id').patient_id.transform('size');z.weight*=len(z)/z.weight.sum()
    x=z[['T','E','cohort','patient_id','weight',*cols]];c=CoxPHFitter(penalizer=.0001);c.fit(x,'T','E',strata=['cohort'],weights_col='weight',cluster_col='patient_id',robust=True)
    s=c.summary.loc['d10'];return dict(hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'])


def nonoverlap(d,include_outcome=False):
    keep=[]
    for _,g in d.groupby('recording_id'):
        last=-np.inf
        for row in g.sort_values('onset_sec').itertuples():
            if row.onset_sec>=last+21600:
                keep.append(row.Index);last=row.offset_sec if include_outcome else row.onset_sec
    return d.loc[keep]


def frailty(data):
    d=data.reset_index(drop=True);c=pd.factorize(d.cohort)[0];p=pd.factorize(d.patient_id)[0];t=(d.remaining_sec.to_numpy()+360)/3600;entry=np.full(len(d),.1);e=d.terminated.to_numpy(int);x=d[['d10','b10']].to_numpy();x-=x.mean(axis=0);k_cohort=c.max()+1
    def nll(q):
        shape=np.exp(q[0]);theta=np.exp(q[1]);a=1/theta;scale=np.exp(q[2:2+k_cohort]);beta=q[2+k_cohort:];lin=x@beta;ht=(t/scale[c])**shape*np.exp(lin);he=(entry/scale[c])**shape*np.exp(lin)
        n=np.bincount(p,weights=e);H=np.bincount(p,weights=ht);L=np.bincount(p,weights=he)
        logh=np.log(shape)-shape*np.log(scale[c])+(shape-1)*np.log(t)+lin
        ll=(e*logh).sum()+np.sum(gammaln(a+n)-gammaln(a)+a*np.log(a+L)-(a+n)*np.log(a+H))
        return -ll
    start=np.r_[0.,-1.,np.zeros(k_cohort),0.,0.];bounds=[(-2.5,2.5),(-8,4)]+[(-8,8)]*k_cohort+[(-3,3)]*2
    opt=minimize(nll,start,bounds=bounds,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10});return opt, np.r_[np.exp(opt.x[:2]),np.exp(opt.x[-2:])]


def frailty_worker(rep):
    ix,cluster=bootstrap_sample(fgroups,rep);z=fdata.iloc[ix].copy();z['patient_id']=cluster
    try:
        opt,v=frailty(z);return v if opt.success else np.full(4,np.nan)
    except (ValueError,FloatingPointError):return np.full(4,np.nan)


def discrete_duration(data):
    """Predictable discrete risk intervals; split on a fixed grid, log duration at interval start."""
    from statsmodels.api import GLM,families,add_constant
    edges=np.unique(np.r_[0.,np.arange(300,3600*4+1,300),np.arange(3600*5,3600*25,3600),np.arange(3600*30,3600*169,3600*6),data.remaining_sec.max()+1])
    rows=[]
    for r in data.itertuples():
        for l,u in zip(edges[:-1],edges[1:]):
            if l>=r.remaining_sec:break
            exposure=min(u,r.remaining_sec)-l
            event=int(r.terminated and r.remaining_sec<=u)
            # A partly observed interval is used with log-exposure offset (piecewise exponential).
            rows.append((r.patient_id,r.cohort,event,exposure,r.d10,r.b10,np.log1p((l+360)/3600)))
    z=pd.DataFrame(rows,columns=['patient','cohort','event','seconds','d10','b10','elapsed']);z['elapsed_sq']=z.elapsed**2;z['density_time']=z.d10*z.elapsed
    cov=pd.concat([z[['d10','b10','elapsed','elapsed_sq','density_time']],pd.get_dummies(z.cohort,drop_first=True,dtype=float)],axis=1)
    x=add_constant(cov);fit=GLM(z.event,x,family=families.Poisson(),offset=np.log(z.seconds/3600)).fit(cov_type='cluster',cov_kwds={'groups':z.patient})
    return [dict(model='piecewise_exponential_discrete',feature=v,estimate=fit.params[v],lo=fit.conf_int().loc[v,0],hi=fit.conf_int().loc[v,1],p=fit.pvalues[v],**counts(data)) for v in ['d10','density_time','elapsed','elapsed_sq']]


def main():
    global fdata,fgroups
    from concurrent.futures import ProcessPoolExecutor
    summary=[];influence=[];support=[];duration=[]
    for pop in ['holter','zenodo']:
        d=history_terms(reference(pop));group=d.groupby('patient_id');d['dmean']=group.d10.transform('mean');d['dw']=d.d10-d.dmean;d['bmean']=group.b10.transform('mean');d['bw']=d.b10-d.bmean
        variation=group.d10.agg(lambda x:x.max()-x.min());repeat=group.size();means=group.d10.mean()
        support.append(dict(population=pop,**counts(d),repeated_patients=int((repeat>1).sum()),varying_patients=int((variation>1e-8).sum()),median_within_range=variation.median(),max_within_range=variation.max(),between_range=means.max()-means.min(),mean_density_vs_episode_count=means.corr(repeat),max_share=repeat.max()/len(d),top3_share=repeat.nlargest(3).sum()/len(d)))
        for v in CHARACTERISTICS.values():d[v+'_mean']=group[v].transform('mean');d[v+'_within']=d[v]-d[v+'_mean']
        specs=[('overall',MODELS['M3']),('within_between',['dmean','dw','bmean','bw']),('within_between_history',['dmean','dw','bmean','bw']+[v+s for v in CHARACTERISTICS.values() for s in ['_mean','_within']])]
        for label,cols in specs:summary+=hr_row(d,label,cols,population=pop)
        varying=variation[variation>1e-8].index;z=d[d.patient_id.isin(varying)]
        if len(z):
            c,_,_=fitted(z,MODELS['M3'],strata='patient_id');summary.extend(dict(population=pop,analysis='patient_stratified',status='fit',**r) for r in estimates(c,'patient_stratified',z))
        past=d[d.f5_running_mean_w6h_density.notna()].copy();past['past_mean']=10*past.f5_running_mean_w6h_density;past['past_dev']=past.d10-past.past_mean;summary+=hr_row(past,'past_only',['b10','past_mean','past_dev'],population=pop)
        # First, capped and non-overlap sensitivities; deterministic order within recording.
        ordered=d.sort_values(['recording_id','onset_sec']);candidates=[('first',ordered.groupby('patient_id').head(1)),('nonoverlap_history',nonoverlap(d)),('nonoverlap_history_and_index',nonoverlap(d,True))]
        for cap in [2,5,10]:candidates.append((f'cap_{cap}',ordered.groupby('patient_id').head(cap)))
        for k in [1,2,3,5]:candidates.append((f'drop_top_{k}',d[~d.patient_id.isin(repeat.nlargest(k).index)]))
        if pop=='holter':
            for cohort in d.cohort.unique():candidates.append((f'exclude_{cohort}',d[d.cohort!=cohort]))
        for label,z in candidates:
            if label.startswith('exclude_'):summary+=hr_row(z,label,['dmean','dw','bmean','bw'],population=pop)
            influence+=hr_row(z,label,MODELS['M3'],population=pop)
        if pop=='zenodo':
            for k in [3,5]:
                z=d[~d.patient_id.isin(repeat.nlargest(k).index)]
                label=f'drop_top_{k}_sparse_descriptive'
                if z.patient_id.nunique()>=5 and z.terminated.sum()>=10:
                    try:
                        fit,_,_=fitted(z,MODELS['M3'])
                        influence.extend(dict(population=pop,analysis=label,status='sparse_descriptive',**r) for r in estimates(fit,'M3',z))
                        continue
                    except Exception:pass
                influence.append(dict(population=pop,analysis=label,status='unsupported',**counts(z)))
        influence.append(dict(population=pop,analysis='equal_patient_weight',feature='d10',status='fit',**counts(d),**weighted_fit(d,['b10','d10'])))
        # Single-patient deletion diagnostics are aggregated before export.
        ratios=[]
        for patient in repeat.index:
            z=d[d.patient_id!=patient]
            try:fit,_,_=fitted(z,MODELS['M3']);ratios.append(np.exp(fit.params_.d10))
            except Exception:continue
        for label,stat in [('min',np.min),('q25',lambda x:np.quantile(x,.25)),('median',np.median),('q75',lambda x:np.quantile(x,.75)),('max',np.max)]:influence.append(dict(population=pop,analysis='leave_one_patient_out_'+label,status='fit',feature='d10',hr=stat(ratios),valid=len(ratios)))
        groups=[x.index.to_numpy() for _,x in d.groupby('patient_id')];x=d[['d10','b10']].to_numpy();t=d.remaining_sec.to_numpy();e=d.terminated.to_numpy(bool);code=pd.factorize(d.cohort)[0];rng=np.random.default_rng(SEED);random=[]
        for rep in range(1000):
            ix=np.array([rng.choice(g) for g in groups]);
            try:random.append(np.exp(Cox(x[ix],t[ix],e[ix],code[ix]).beta[0]))
            except (ValueError,np.linalg.LinAlgError):continue
        influence.append(dict(population=pop,analysis='random_one_per_patient_1000',feature='d10',hr=np.median(random),lo=np.quantile(random,.025),hi=np.quantile(random,.975),valid=len(random),status='fit',episodes=len(groups),patients=len(groups)))
        fdata=d;fgroups=patient_groups(d);opt,point=frailty(d)
        with ProcessPoolExecutor(max_workers=2) as pool:boot=np.asarray(list(pool.map(frailty_worker,range(500),chunksize=5)))
        for i,feature in enumerate(['shape','frailty_variance','density_hr','burden_hr']):duration.append(dict(population=pop,model='left_truncated_shared_gamma_weibull',feature=feature,estimate=point[i],lo=np.nanquantile(boot[:,i],.025),hi=np.nanquantile(boot[:,i],.975),valid=np.isfinite(boot[:,i]).sum(),status=str(opt.success),**counts(d)))
        duration.extend(dict(population=pop,**r) for r in discrete_duration(d))
        print(pop,'heterogeneity and duration-dependent models complete',flush=True)
    pd.DataFrame(summary).to_csv(OUT/'within_between_summary.csv',index=False);pd.DataFrame(influence).to_csv(OUT/'patient_influence_summary.csv',index=False);pd.DataFrame(support).to_csv(OUT/'patient_variation_support.csv',index=False);pd.DataFrame(duration).to_csv(OUT/'density_duration_interactions.csv',index=False)


if __name__=='__main__':main()
