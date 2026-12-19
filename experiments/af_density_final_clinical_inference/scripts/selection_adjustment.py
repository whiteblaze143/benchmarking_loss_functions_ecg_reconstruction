"""Two-part history and progressive adjustment in the locked population."""
from itertools import combinations, permutations
from math import factorial
import numpy as np
import pandas as pd
from common import *
from fast_cox import Cox
from concurrent.futures import ProcessPoolExecutor

CHARACTERISTICS={'N':'w6h_log_runs','L':'log_exact_last_dur','R':'w6h_log_recency','S':'w6h_longest_share_fill'}
T=['prior_count_log','prior_resolved_rate','prior_history_known']


def history_terms(d):
    d=d.copy(); d['prior_count_log']=np.log1p(d.f4_n_prior_resolved_60m)
    d['prior_history_known']=(d.f4_n_prior_resolved_60m>0).astype(float)
    d['prior_resolved_rate']=d.f4_raw_prior_term_rate_60m.fillna(.5)-.5
    d['prior_resolved_rate']*=d.prior_history_known
    return d


def selection():
    all_data=history_terms(reference('holter',False));rows=[];descriptions=[]
    d=all_data.copy();d['preceding_af']=(d.b10>0).astype(float);d['density_defined']=d.d10.notna().astype(float)
    d['conditional_burden']=(d.b10-d.loc[d.preceding_af==1,'b10'].mean())*d.preceding_af
    d['conditional_density']=(d.d10-d.loc[d.density_defined==1,'d10'].mean()).fillna(0.)
    d['time_monitored_hours']=(d.onset_sec-d.recording_start)/3600;d['record_length_hours']=(d.recording_end-d.recording_start)/3600
    d['future_eligible_episodes']=d.groupby('recording_id').f4_n_prior_landmark_eps.transform('max')-d.f4_n_prior_landmark_eps
    from timelines import read_timelines,coalesce
    counts_by_record={f'{cohort}:{record}':sum(r=='AF' for _,_,r in coalesce(g)) for (cohort,record),g in read_timelines().groupby(['cohort','record'])}
    d['previous_annotated_runs']=d.episode_order-1
    d['subsequent_annotated_runs']=d.recording_id.map(counts_by_record)-d.episode_order
    d['first_annotated_run']=(d.episode_order==1).astype(int)
    d['first_eligible']=(d.f4_n_prior_landmark_eps==0).astype(int)
    candidates={'Z1':['preceding_af'],'Z2':['preceding_af','conditional_burden'],'Z3':['preceding_af','conditional_burden','conditional_density'],'Z4':['preceding_af','conditional_burden','conditional_density',*CHARACTERISTICS.values(),'has_prior_af'],'Z5':['preceding_af','conditional_burden','conditional_density',*CHARACTERISTICS.values(),'has_prior_af',*T]}
    memberships=d.groupby('patient_id').preceding_af.nunique(); both=memberships[memberships>1].index
    for name,z in [('all',d),*list(d.groupby('cohort')),('both_status_patients',d[d.patient_id.isin(both)])]:
        for label,x in [('all_eligible',z),('zero_burden',z[z.preceding_af==0]),('density_defined',z[z.density_defined==1])]:
            stats=dict(subset=name,population=label,**counts(x),km_60=km_prob(x),single_episode_patients=int((x.patient_id.value_counts()==1).sum()),first_eligible_fraction=x.first_eligible.mean(),first_annotated_fraction=x.first_annotated_run.mean(),prior_history_fraction=x.prior_history_known.mean())
            for v in ['remaining_sec','time_monitored_hours','record_length_hours','episode_order','f4_n_prior_landmark_eps','future_eligible_episodes','previous_annotated_runs','subsequent_annotated_runs']:
                stats[v+'_median']=x[v].median()
            descriptions.append(stats)
        for model,cols in candidates.items():
            if not supported(z):rows.append(dict(subset=name,model=model,status='unsupported',**counts(z)));continue
            try:
                fit,_,_=fitted(z,cols);rows.extend(dict(subset=name,status='fit',**r) for r in estimates(fit,model,z))
            except Exception as exc:rows.append(dict(subset=name,model=model,status=type(exc).__name__,**counts(z)))
    pd.DataFrame(rows).to_csv(OUT/'zero_burden_models.csv',index=False);pd.DataFrame(descriptions).to_csv(OUT/'density_population_selection.csv',index=False)


def setup():
    global data,specs,matrices,groups,code,time,event
    data=history_terms(reference('holter'));groups=patient_groups(data);code=pd.factorize(data.cohort)[0];time=data.remaining_sec.to_numpy();event=data.terminated.to_numpy(bool)
    specs={''.join(subset) or 'none':['d10','b10']+[CHARACTERISTICS[v] for v in subset] for degree in range(5) for subset in combinations(CHARACTERISTICS,degree)}
    specs.update({'density_only':['d10'],'all_plus_T':['d10','b10',*CHARACTERISTICS.values(),*T]})
    matrices={k:data[v].to_numpy() for k,v in specs.items()}


def refit(rep):
    idx,_=bootstrap_sample(groups,rep);result=[]
    for name,x in matrices.items():
        try: result.append(Cox(x[idx],time[idx],event[idx],code[idx]).beta[0])
        except (ValueError,np.linalg.LinAlgError):result.append(np.nan)
    return result


def adjustment(draws=2000):
    setup();rows=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=3) as pool:boot=np.array(list(pool.map(refit,range(draws),chunksize=8)))
    for i,(name,cols) in enumerate(specs.items()):
        fit,_,_=fitted(data,cols);s=fit.summary.loc['d10'];b=boot[:,i]
        subset_row=dict(subset=name,variables=' + '.join(cols),episodes=len(data),patients=data.patient_id.nunique(),coefficient=fit.params_.d10,hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],boot_lo=np.exp(np.nanquantile(b,.025)),boot_hi=np.exp(np.nanquantile(b,.975)),valid=np.isfinite(b).sum(),failed=draws-np.isfinite(b).sum(),partial_loglik=fit.log_likelihood_,AIC=fit.AIC_partial_,convergence_warning=fit.clinical_convergence_warning)
        rows.append(subset_row)
        for c in cols:
            y=data[c].to_numpy();x=data[[v for v in cols if v!=c]].to_numpy()
            if x.shape[1]:
                x=np.column_stack([np.ones(len(x)),x]);res=y-x@np.linalg.lstsq(x,y,rcond=None)[0];vif=np.sum((y-y.mean())**2)/np.sum(res**2) if np.sum(res**2)>0 else np.inf
            else:vif=1.
            for c2 in cols:
                diagnostics.append(dict(subset=name,feature=c,other=c2,correlation=data[c].corr(data[c2]),vif=vif))
    result=pd.DataFrame(rows);base=result.loc[result.subset=='none','coefficient'].iloc[0];result['coefficient_change_from_burden']=result.coefficient-base
    result.to_csv(OUT/'all_history_subsets.csv',index=False);pd.DataFrame(diagnostics).to_csv(OUT/'history_collinearity.csv',index=False)
    display={'A':'density_only','B':'none','C':'N','D':'L','E':'R','F':'S','G':'LR','H':'NLR','I':'NLRS','J':'all_plus_T'}
    progress=pd.DataFrame([dict(model=m,**result.loc[result.subset==key].iloc[0].to_dict()) for m,key in display.items()]);progress.to_csv(OUT/'progressive_adjustment.csv',index=False)
    beta=dict(zip(result.subset,result.coefficient));positions={k:n for n,k in enumerate(specs)};effects=[]
    for feature in CHARACTERISTICS:
        changes=[];pairs=[]
        for order in permutations(CHARACTERISTICS):
            past=order[:order.index(feature)];key=''.join(v for v in CHARACTERISTICS if v in past) or 'none';next_key=''.join(v for v in CHARACTERISTICS if v in (*past,feature))
            changes.append(beta[next_key]-beta[key]);pairs.append(boot[:,positions[next_key]]-boot[:,positions[key]])
        b=np.mean(pairs,axis=0);effects.append(dict(feature=feature,coefficient_change=np.mean(changes),lo=np.nanquantile(b,.025),hi=np.nanquantile(b,.975),valid=np.isfinite(b).sum()))
    pd.DataFrame(effects).to_csv(OUT/'history_order_average_changes.csv',index=False)
    print('Progressive models completed',flush=True)


if __name__=='__main__':
    selection();adjustment()
