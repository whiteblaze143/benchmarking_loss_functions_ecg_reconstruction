"""Persist patient-specific diagnostics outside the repository; export only aggregates."""
from common import *
from timelines import PRIVATE


def main():
    rows=[];contrib=[];cohort_summary=[]
    for pop in ['holter','zenodo']:
        d=reference(pop)
        for cohort,x in [('all',d),*list(d.groupby('cohort'))]:
            g=x.groupby('patient_id');n=g.size();var=g.w6h_density.agg(lambda y:y.max()-y.min());means=g.w6h_density.mean();hrs=g.apply(lambda y:((y.recording_end-y.recording_start)/3600).median(),include_groups=False)
            cohort_summary.append(dict(population=pop,cohort=cohort,episodes=len(x),patients=len(n),repeated_patients=int((n>1).sum()),varying_patients=int((var>1e-8).sum()),median_episodes=n.median(),maximum_episodes=n.max(),median_recording_hours=hrs.median(),density_ceiling_fraction=(x.w6h_density>=1-1e-8).mean(),median_within_density_range=var.median(),median_within_range_among_varying=var[var>1e-8].median(),between_density_range=means.max()-means.min(),density_mean_frequency_correlation=means.corr(n)))
        for patient,g in d.groupby('patient_id'):
            contrib.append(dict(population=pop,patient_id=patient,episodes=len(g),density_min=g.w6h_density.min(),density_max=g.w6h_density.max(),recording_hours=((g.recording_end-g.recording_start)/3600).median()))
            z=d[d.patient_id!=patient]
            for label in ['M3','M5']:
                try:
                    fit,_,_=fitted(z,MODELS[label]);rows.append(dict(population=pop,patient_id=patient,model=label,hr=np.exp(fit.params_.d10),status='fit'))
                except Exception as exc:rows.append(dict(population=pop,patient_id=patient,model=label,status=type(exc).__name__))
    pd.DataFrame(rows).to_csv(PRIVATE/'patient_leave_one_out_PRIVATE.csv',index=False);pd.DataFrame(contrib).to_csv(PRIVATE/'patient_contribution_PRIVATE.csv',index=False)
    z=pd.DataFrame(rows);s=z[z.status=='fit'].groupby(['population','model']).hr.agg(min='min',q25=lambda x:x.quantile(.25),median='median',q75=lambda x:x.quantile(.75),max='max',valid='count').reset_index();s.to_csv(OUT/'patient_loo_model_summary.csv',index=False)
    pd.DataFrame(cohort_summary).to_csv(OUT/'patient_cohort_support.csv',index=False)
    print('Private influence diagnostics complete',flush=True)

if __name__=='__main__':main()
