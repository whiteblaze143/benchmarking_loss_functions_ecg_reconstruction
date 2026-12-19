"""Held-out, past-only prediction using interpretable prior-history comparators."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,score,COHORTS,patient_groups,bootstrap_sample
from analyze import metrics
from timelines import read_timelines,coalesce
from common_survival import fit_model_state,predict_model_state
from prior_history import augment


def main():
    timeline=read_timelines();records={(c,f'{c}:{r}'):coalesce(g) for (c,r),g in timeline.groupby(['cohort','record'])};h=augment(reference('holter',False),records);z=augment(reference('zenodo',False),records)
    for d in (h,z):
        d['f4_n_prior_term_60m']=d.new_term;d['f4_n_prior_nonterm_60m']=d.new_nonterm;d['f4_n_prior_resolved_60m']=d.new_resolved
    history=['f4_n_prior_term_60m','f4_n_prior_nonterm_60m','eb_prior_prob_60m']
    arms={'prior_duration':['log_exact_last_dur','has_prior_af'],'duration_recovery':['log_exact_last_dur','has_prior_af','w6h_log_recency'],'recent_outcome':['new_recent_outcome','new_recent_available'],'cumulative_history':history,'duration_history':['log_exact_last_dur','has_prior_af',*history]}
    rows=[]
    for cohort in [*COHORTS,'ZENODO']:
        tr=(h if cohort=='ZENODO' else h[h.cohort!=cohort]).reset_index(drop=True);te=(z if cohort=='ZENODO' else h[h.cohort==cohort]).reset_index(drop=True);assert set(tr.patient_id).isdisjoint(te.patient_id);pred={}
        specs={'population':('M00_KaplanMeier',[])}
        for arm,cols in arms.items():
            specs[arm]=('M17_LogisticHazard',cols);specs[arm+'_density']=('M17_LogisticHazard',cols+['w6h_density_fill','w6h_zero'])
        for arm,(model,cols) in specs.items():
            state=fit_model_state(model,tr,cols,seed=2026,device='cpu');p,_=predict_model_state(state,te);pred[arm]=p;au,brier=score(te,p)
            _,y,w=metrics.corrected_ipcw_B_numpy(te.remaining_sec.to_numpy(float),te.terminated.to_numpy(int),3600);cal=metrics.eval_cal(y,w,p)
            rows.append(dict(cohort=cohort,arm=arm,episodes=len(te),patients=te.patient_id.nunique(),auroc=au,brier=brier,calibration_intercept=cal['cal_logit_int'],calibration_slope=cal['cal_slope']))
        for arm in arms:
            a=pred[arm];b=pred[arm+'_density'];point=score(te,b)-score(te,a);groups=patient_groups(te);boot=[]
            for rep in range(500):
                ix,_=bootstrap_sample(groups,rep);boot.append(score(te.iloc[ix],b[ix])-score(te.iloc[ix],a[ix]))
            boot=np.array(boot)
            for j,metric in enumerate(['auroc','brier']):rows.append(dict(cohort=cohort,arm=arm+'_density minus '+arm,episodes=len(te),patients=te.patient_id.nunique(),metric=metric,delta=point[j],lo=np.nanquantile(boot[:,j],.025),hi=np.nanquantile(boot[:,j],.975),valid=np.isfinite(boot[:,j]).sum()))
        print(cohort,flush=True)
    pd.DataFrame(rows).to_csv(BASE/'results/history_comparator_prediction.csv',index=False)
if __name__=='__main__':
    import torch;torch.set_num_threads(1);main()
