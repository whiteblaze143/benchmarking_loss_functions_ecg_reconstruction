"""Compare prior features computed from full and prediction-time-truncated records."""
from pathlib import Path
import sys
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from timelines import read_timelines,coalesce
from construct import bridge_short_nonaf
from prediction import past_outcomes


def truncate(seq,t):
    return [(s,min(e,t),r) for s,e,r in seq if s<t]


def main():
    records={(c,f'{c}:{r}'):coalesce(g) for (c,p,r),g in read_timelines().groupby(['cohort','patient','record'])};out=[]
    for scope in ['sustained30','reconstructed30']:
        d=pd.read_parquet(PRIVATE/(scope+'.parquet'));counts={}
        for row in d.itertuples(index=False):
            key=(row.cohort,row.recording_id);t=row.onset_sec+360;raw=records[key];full=bridge_short_nonaf(raw);truncated=bridge_short_nonaf(truncate(raw,t));a=past_outcomes(full,row.onset_sec,t);b=past_outcomes(truncated,row.onset_sec,t);cohort=row.cohort
            if cohort not in counts:counts[cohort]=[0,0]
            counts[cohort][0]+=1;counts[cohort][1]+=int(a!=b)
        out.extend(dict(definition=scope,cohort=c,episodes=v[0],future_sensitive=v[1]) for c,v in counts.items())
    result=pd.DataFrame(out);result.to_csv(BASE/'results/prior_future_perturbation.csv',index=False);print(result.to_string(index=False));assert result.future_sensitive.sum()==0,'prior history changes when future observations are removed'
if __name__=='__main__':main()
