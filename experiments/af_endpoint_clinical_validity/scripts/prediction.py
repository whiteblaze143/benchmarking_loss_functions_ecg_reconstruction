"""Held-out prediction with retrospectively confirmed 30-second event history."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
sys.path.insert(0,str(BASE/'scripts'))
sys.path.insert(0,str(ROOT/'experiments/af_density_estimand_validity_audit/scripts'))
from common import COHORTS,patient_groups,bootstrap_sample,score
from analyze import metrics
from timelines import read_timelines,coalesce
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
from sustained_endpoint import sustained
from construct import bridge_short_nonaf


def past_outcomes(seq,index_onset,prediction_time):
    term=nonterm=unresolved=0
    for i,(s,e,r) in enumerate(seq):
        if s>=index_onset:break
        if r!='AF' or i==0 or seq[i-1][2]!='nonAF' or s+360>=prediction_time:continue
        # Do not count the ongoing reconstructed episode as its own prior history.
        if s<=index_onset<e:continue
        if e-s<=360:continue
        t,event,_=sustained(seq,s,360,30);candidate=s+360+t;horizon=s+3960
        if event and candidate<=horizon and candidate+30<=prediction_time:term+=1
        elif horizon+30<=prediction_time and candidate>horizon:nonterm+=1
        else:unresolved+=1
    return term,nonterm,unresolved


def prepare(d,records):
    d=d.copy();vals=[]
    for r in d.itertuples(index=False):vals.append(past_outcomes(records[(r.cohort,r.recording_id)],r.onset_sec,r.onset_sec+360))
    a=np.asarray(vals);d['f4_n_prior_term_60m']=a[:,0];d['f4_n_prior_nonterm_60m']=a[:,1];d['f4_n_prior_resolved_60m']=a[:,0]+a[:,1];d['new_unresolved']=a[:,2]
    return d


def main():
    timeline=read_timelines();records={(c,f'{c}:{r}'):bridge_short_nonaf(coalesce(g)) for (c,p,r),g in timeline.groupby(['cohort','patient','record'])};rows=[];hist=[]
    for scope in ['natural','matched']:
        for definition in ['sustained30','reconstructed30']:
            prefix='' if scope=='natural' else 'matched_';d=prepare(pd.read_parquet(PRIVATE/(prefix+definition+'.parquet')),records);h=d[d.cohort!='ZENODO'].reset_index(drop=True);z=d[d.cohort=='ZENODO'].reset_index(drop=True)
            for pop,part in [('Holter',h),('Vilnius',z)]:hist.append(dict(scope=scope,definition=definition,population=pop,episodes=len(part),patients=part.patient_id.nunique(),resolved_history_sum=int(part.f4_n_prior_resolved_60m.sum()),unresolved_history_sum=int(part.new_unresolved.sum()),episodes_with_history=int((part.f4_n_prior_resolved_60m>0).sum())))
            for cohort in [*COHORTS,'ZENODO']:
                tr=h if cohort=='ZENODO' else h[h.cohort!=cohort].reset_index(drop=True);te=z if cohort=='ZENODO' else h[h.cohort==cohort].reset_index(drop=True)
                assert set(tr.patient_id).isdisjoint(te.patient_id);pred={}
                for arm in ['A3_ConvHistory','A5_ConvHistory_Pers','A6_Pers_Density']:
                    state=fit_model_state('M17_LogisticHazard',tr,LOCKED_ARMS[arm],seed=2026,device='cpu');p,_=predict_model_state(state,te);pred[arm]=p;auc,brier=score(te,p)
                    _,y,w=metrics.corrected_ipcw_B_numpy(te.remaining_sec.to_numpy(float),te.terminated.to_numpy(int),3600);cal=metrics.eval_cal(y,w,p)
                    rows.append(dict(scope=scope,definition=definition,cohort=cohort,arm=arm,episodes=len(te),patients=te.patient_id.nunique(),events_60=int(((te.remaining_sec<=3600)&te.terminated).sum()),auroc=auc,brier=brier,calibration_intercept=cal['cal_logit_int'],calibration_slope=cal['cal_slope']))
                groups=patient_groups(te)
                for a,b in [('A3_ConvHistory','A5_ConvHistory_Pers'),('A5_ConvHistory_Pers','A6_Pers_Density')]:
                    point=score(te,pred[b])-score(te,pred[a]);bs=[]
                    for rep in range(500):
                        ix,_=bootstrap_sample(groups,rep);bs.append(score(te.iloc[ix],pred[b][ix])-score(te.iloc[ix],pred[a][ix]))
                    bs=np.asarray(bs)
                    for j,metric in enumerate(['auroc','brier']):
                        v=bs[:,j];v=v[np.isfinite(v)]
                        rows.append(dict(scope=scope,definition=definition,cohort=cohort,arm=b+' minus '+a,metric=metric,episodes=len(te),patients=te.patient_id.nunique(),delta=point[j],lo=np.quantile(v,.025) if len(v) else np.nan,hi=np.quantile(v,.975) if len(v) else np.nan,valid=len(v)))
                print(scope,definition,cohort,flush=True)
    pd.DataFrame(rows).to_csv(BASE/'results/prediction_held_out.csv',index=False);pd.DataFrame(hist).to_csv(BASE/'results/prior_outcome_availability.csv',index=False)
if __name__=='__main__':
    import torch;torch.set_num_threads(1);main()
