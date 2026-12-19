"""Count every prior known-onset eligible episode available before each prediction."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,patient_groups,bootstrap_sample,score,COHORTS
from timelines import read_timelines,coalesce
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state


def augment(d,records):
    d=d.copy();rows=[]
    for r in d.itertuples(index=False):
        seq=records[(r.cohort,r.recording_id)];landmark=r.onset_sec+360;term=nonterm=unresolved=0;recent=0;recent_available=0
        for i,(s,e,rhythm) in enumerate(seq):
            if s>=r.onset_sec:break
            if rhythm!='AF' or i==0 or seq[i-1][2]!='nonAF' or e-s<=360:continue
            if e-s<=3960 and i+1<len(seq) and seq[i+1][2]=='nonAF' and e<=landmark:term+=1;recent=1;recent_available=1
            elif s+3960<=landmark and e-s>=3960:nonterm+=1;recent=0;recent_available=1
            else:unresolved+=1
        rows.append((term,nonterm,unresolved,recent,recent_available))
    arr=np.asarray(rows);d['new_term']=arr[:,0];d['new_nonterm']=arr[:,1];d['new_unresolved']=arr[:,2];d['new_resolved']=arr[:,0]+arr[:,1];d['new_recent_outcome']=arr[:,3];d['new_recent_available']=arr[:,4]
    return d


def main():
    timeline=read_timelines();records={(c,f'{c}:{r}'):coalesce(g) for (c,r),g in timeline.groupby(['cohort','record'])};h=augment(reference('holter',False),records);z=augment(reference('zenodo',False),records)
    rows=[]
    for label,d in [('Holter',h),('Vilnius',z)]:
        rows.append(dict(population=label,episodes=len(d),patients=d.patient_id.nunique(),old_resolved_total=int(d.f4_n_prior_resolved_60m.sum()),expanded_resolved_total=int(d.new_resolved.sum()),episodes_more_history=int((d.new_resolved>d.f4_n_prior_resolved_60m).sum()),patients_more_history=d.loc[d.new_resolved>d.f4_n_prior_resolved_60m,'patient_id'].nunique(),expanded_unresolved_total=int(d.new_unresolved.sum())))
    pd.DataFrame(rows).to_csv(OUT/'prior_history_availability.csv',index=False)
    metrics=[]
    for model in ['M03_RegDiscreteLogit','M17_LogisticHazard']:
        for typ in ['locked','expanded']:
            train=h.copy();test=z.copy()
            if typ=='expanded':
                for d in [train,test]:
                    d['f4_n_prior_term_60m']=d.new_term;d['f4_n_prior_nonterm_60m']=d.new_nonterm;d['f4_n_prior_resolved_60m']=d.new_resolved
            for cohort in [*COHORTS,'ZENODO']:
                tr=train if cohort=='ZENODO' else train[train.cohort!=cohort];te=test if cohort=='ZENODO' else train[train.cohort==cohort];pred={}
                for arm in ['A3_ConvHistory','A5_ConvHistory_Pers','A6_Pers_Density']:
                    state=fit_model_state(model,tr.reset_index(drop=True),LOCKED_ARMS[arm],seed=2026,device='cpu');pred[arm]=predict_model_state(state,te.reset_index(drop=True))[0]
                    auc,brier=score(te,pred[arm]);metrics.append(dict(model=model,history=typ,cohort=cohort,arm=arm,episodes=len(te),patients=te.patient_id.nunique(),auroc=auc,brier=brier))
                for a,b in [('A3_ConvHistory','A5_ConvHistory_Pers'),('A5_ConvHistory_Pers','A6_Pers_Density')]:
                    groups=patient_groups(te.reset_index(drop=True));rng=[];point=score(te,pred[b])-score(te,pred[a]);
                    for rep in range(500):
                        idx,_=bootstrap_sample(groups,rep);sub=te.iloc[idx];rng.append(score(sub,pred[b][idx])-score(sub,pred[a][idx]))
                    q=np.asarray(rng)
                    for j,metric in enumerate(['auroc','brier']):metrics.append(dict(model=model,history=typ,cohort=cohort,arm=b+' minus '+a,metric=metric,episodes=len(te),patients=te.patient_id.nunique(),delta=point[j],lo=np.nanquantile(q[:,j],.025),hi=np.nanquantile(q[:,j],.975),valid=np.isfinite(q[:,j]).sum()))
            print(model,typ,flush=True)
    pd.DataFrame(metrics).to_csv(OUT/'expanded_prior_history_prediction.csv',index=False)

if __name__=='__main__':
    import torch;torch.set_num_threads(1);main()
