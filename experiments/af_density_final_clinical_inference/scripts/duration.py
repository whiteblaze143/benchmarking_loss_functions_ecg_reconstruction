"""Censor-aware duration distributions, restricted means and dynamic landmarks."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from common import *
from fast_cox import Cox

TIMES=np.array([0,15,30,54,60,120,180,240,360,720,1440])*60
TAUS=np.array([60,120,240])*60


def km_survival(time,event,at):
    unique,inv=np.unique(time,return_inverse=True);n=np.bincount(inv);deaths=np.bincount(inv,weights=event);risk=len(time)-np.r_[0,np.cumsum(n)[:-1]]
    survivor=np.cumprod(1-deaths/risk);ix=np.searchsorted(unique,at,side='right')-1
    return np.where(ix<0,1.,survivor[np.maximum(ix,0)])


def km_rmst(time,event,horizon):
    grid=np.r_[0.,np.unique(time[(time>0)&(time<horizon)&event]),horizon]
    return np.sum(np.diff(grid)*km_survival(time,event,grid[:-1]))/60


def grouping(data):
    d=data.copy();x=d.w6h_density
    d['clinical']=pd.cut(x,[-1e-9,.5,.75,.9,1.000001],labels=['≤.50','.50–.75','.75–.90','>.90'])
    d['ceiling']=np.where(x>=1-1e-8,'equal_one','below_one')
    d['tertiles']=pd.qcut(x,3,duplicates='drop').astype(str);d['quartiles']=pd.qcut(x,4,duplicates='drop').astype(str)
    d['burden_bin']=pd.cut(d.w6h_burden,[-1e-9,.25,.5,.75,1.01]);d['comparable_burden']=d.burden_bin.astype(str)+' '+np.where(x>=.75,'high','low')
    d['binary']=np.where(x>=.75,'high','low')
    return d


def km_tables():
    rows=[];rmst=[];hist=[]
    for pop in ['holter','zenodo']:
        d=grouping(reference(pop));
        for cohort,z in [('all',d),*list(d.groupby('cohort'))]:
            # Public heatmap contains only aggregate cells, no individual times.
            bins=np.linspace(0,1,11);dur_bins=np.r_[0.,np.geomspace(1,1440*60,25),np.inf]
            for status,x in z.groupby('terminated'):
                density_values=x.w6h_density.clip(0,1)
                h,_,_=np.histogram2d(density_values,x.remaining_sec,bins=[bins,dur_bins]);
                for i,j in zip(*np.nonzero(h)):
                    density_upper=(density_values<=bins[i+1]) if i==len(bins)-2 else (density_values<bins[i+1])
                    within=(density_values>=bins[i])&density_upper&(x.remaining_sec>=dur_bins[j])&(x.remaining_sec<dur_bins[j+1])
                    hist.append(dict(population=pop,cohort=cohort,terminated=status,density_low=bins[i],density_high=bins[i+1],duration_low=dur_bins[j],duration_high=dur_bins[j+1],episodes=int(h[i,j]),patients=x.loc[within,'patient_id'].nunique()))
            for scheme in ['clinical','ceiling','tertiles','quartiles','comparable_burden','binary']:
                for label,x in z.groupby(scheme,observed=True):
                    x=x.reset_index(drop=True);t=x.remaining_sec.to_numpy();e=x.terminated.to_numpy(bool);base=dict(population=pop,cohort=cohort,scheme=scheme,group=str(label),total_censored=int((~e).sum()),**counts(x))
                    groups=patient_groups(x);ps=km_survival(t,e,TIMES);r=[km_rmst(t,e,h) for h in TAUS];med=np.unique(t[e]);med=med[km_survival(t,e,med)<=.5];median=med.min()/60 if len(med) else np.nan
                    boot=[];rb=[];mb=[]
                    if x.patient_id.nunique()>=3:
                        for rep in range(500):
                            ix,_=bootstrap_sample(groups,rep);boot.append(km_survival(t[ix],e[ix],TIMES));rb.append([km_rmst(t[ix],e[ix],h) for h in TAUS]);candidate=np.unique(t[ix][e[ix]]);candidate=candidate[km_survival(t[ix],e[ix],candidate)<=.5];mb.append(candidate.min()/60 if len(candidate) else np.nan)
                    for j,h in enumerate(TIMES):rows.append(dict(**base,minute=h/60,at_risk=int((t>=h).sum()),survival=ps[j],lo=np.quantile(np.asarray(boot)[:,j],.025) if boot else np.nan,hi=np.quantile(np.asarray(boot)[:,j],.975) if boot else np.nan,median_remaining_min=median,median_lo=np.nanquantile(mb,.025) if np.isfinite(mb).any() else np.nan,median_hi=np.nanquantile(mb,.975) if np.isfinite(mb).any() else np.nan,median_valid=np.isfinite(mb).sum(),valid=len(boot)))
                    for j,h in enumerate(TAUS):rmst.append(dict(**base,model='KM',horizon_min=h/60,estimate_min=r[j],lo=np.quantile(np.asarray(rb)[:,j],.025) if rb else np.nan,hi=np.quantile(np.asarray(rb)[:,j],.975) if rb else np.nan,valid=len(rb)))
    pd.DataFrame(rows).to_csv(OUT/'km_density_groups.csv',index=False);pd.DataFrame(hist).to_csv(OUT/'duration_heatmap.csv',index=False);pd.DataFrame(rmst).to_csv(OUT/'rmst_group_estimates.csv',index=False)


def rmst_adjusted(fit,x,code,levels):
    grid=np.unique(np.r_[0.,TAUS,*[v[0][v[0]<TAUS[-1]] for v in fit.baselines.values()]])
    survival=1-fit.standardized(x,code,grid[:-1],np.asarray(levels)*10)
    return np.array([(survival[grid[:-1]<h]*np.diff(grid)[grid[:-1]<h,None]).sum(axis=0)/60 for h in TAUS])


def rmst_worker(rep):
    ix,_=bootstrap_sample(rgroups,rep) if rep>=0 else (np.arange(len(rd)),None);x=rx[ix];t=rt[ix];e=re[ix];c=rc[ix]
    try:
        fit=Cox(x,t,e,c);values=rmst_adjusted(fit,rx,rc,[.5,.9]);return np.column_stack([values,values[:,1]-values[:,0]])
    except (ValueError,np.linalg.LinAlgError):return np.full((3,3),np.nan)


def rmst_contrasts():
    global rd,rx,rt,re,rc,rgroups
    rows=[]
    for pop in ['holter','zenodo']:
        rd=reference(pop);rt=rd.remaining_sec.to_numpy();re=rd.terminated.to_numpy(bool);rc=pd.factorize(rd.cohort)[0];rgroups=patient_groups(rd)
        for model in ['M3','M5']:
            cols=['d10']+[c for c in MODELS[model] if c!='d10' and rd[c].std()>1e-9];rx=rd[cols].to_numpy();point=rmst_worker(-1)
            with ProcessPoolExecutor(max_workers=2) as pool:bs=np.asarray(list(pool.map(rmst_worker,range(1000),chunksize=8)))
            for i,h in enumerate(TAUS):
                for j,label in enumerate(['density_0.50','density_0.90','difference_0.90_minus_0.50']):rows.append(dict(population=pop,model=model,horizon_min=h/60,contrast=label,estimate_min=point[i,j],lo=np.nanquantile(bs[:,i,j],.025),hi=np.nanquantile(bs[:,i,j],.975),valid=np.isfinite(bs[:,i,j]).sum(),**counts(rd)))
        # Paired unadjusted high versus low, resampling all patients together.
        high=rd.w6h_density.to_numpy()>=.75
        def delta(ix):
            a=ix[high[ix]];b=ix[~high[ix]]
            if not len(a) or not len(b):return np.full(3,np.nan)
            return np.array([km_rmst(rt[a],re[a],h)-km_rmst(rt[b],re[b],h) for h in TAUS])
        point=delta(np.arange(len(rd)));bs=np.array([delta(bootstrap_sample(rgroups,rep)[0]) for rep in range(1000)])
        for j,h in enumerate(TAUS):rows.append(dict(population=pop,model='KM',horizon_min=h/60,contrast='high_vs_low',estimate_min=point[j],lo=np.nanquantile(bs[:,j],.025),hi=np.nanquantile(bs[:,j],.975),valid=np.isfinite(bs[:,j]).sum(),**counts(rd)))
    pd.DataFrame(rows).to_csv(OUT/'restricted_mean_duration.csv',index=False)


def dynamic():
    rows=[]
    for pop in ['holter','zenodo']:
        original=reference(pop)
        for landmark in [6,15,30,60,120,240,360,720,1440]:
            d=original[(original.remaining_sec+360)>landmark*60].copy().reset_index(drop=True)
            d['remaining_sec']=d.remaining_sec+360-landmark*60;d['T']=d.remaining_sec;d['E']=d.terminated.astype(int)
            row=dict(population=pop,landmark_min=landmark,**counts(d),km_probability=km_prob(d));
            if not supported(d):rows.append(dict(**row,status='unsupported'));continue
            code=pd.factorize(d.cohort)[0];groups=patient_groups(d);x=d[['d10','b10']].to_numpy();t=d.remaining_sec.to_numpy();e=d.terminated.to_numpy(bool)
            try:
                fit=Cox(x,t,e,code);prob=fit.standardized(x,code,[3600],[5.,9.])[0];bs=[]
                for rep in range(1000):
                    ix,_=bootstrap_sample(groups,rep)
                    try:
                        vals=Cox(x[ix],t[ix],e[ix],code[ix]).standardized(x,code,[3600],[5.,9.])[0]
                        if np.isfinite(vals).all():bs.append(np.r_[vals,vals[1]-vals[0]])
                    except (ValueError,np.linalg.LinAlgError):continue
                ar=np.asarray(bs);lo,hi=np.quantile(ar,[.025,.975],axis=0)
                rows.append(dict(**row,status='fit',density_05=prob[0],density_09=prob[1],difference=prob[1]-prob[0],prob05_lo=lo[0],prob05_hi=hi[0],prob09_lo=lo[1],prob09_hi=hi[1],lo=lo[2],hi=hi[2],valid=len(bs)))
            except (ValueError,np.linalg.LinAlgError) as exc:rows.append(dict(**row,status=str(exc)))
    pd.DataFrame(rows).to_csv(OUT/'dynamic_landmark_probabilities.csv',index=False)


if __name__=='__main__':
    dynamic();km_tables();rmst_contrasts();print('duration analyses complete',flush=True)
