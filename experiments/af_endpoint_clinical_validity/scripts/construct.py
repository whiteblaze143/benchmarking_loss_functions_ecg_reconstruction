"""Reconstruct matched AF episode populations under explicit 30-second rules."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]; ROOT=BASE.parents[1]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local');PRIVATE.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
sys.path.insert(0,str(ROOT/'experiments/af_density_estimand_validity_audit/scripts'))
from common import reference
from timelines import read_timelines,coalesce,extension
from sustained_endpoint import sustained


def bridge_short_nonaf(intervals,threshold=30.):
    """Replace only completely observed AF/nonAF/AF gaps shorter than threshold."""
    seq=[list(v) for v in intervals]
    for i in range(1,len(seq)-1):
        a,b,r=seq[i];left=seq[i-1];right=seq[i+1]
        if r=='nonAF' and b-a<threshold and left[2]==right[2]=='AF' and abs(left[1]-a)<1e-6 and abs(b-right[0])<1e-6:
            seq[i][2]='AF'
    out=[]
    for a,b,r in seq:
        if out and out[-1][2]==r and abs(out[-1][1]-a)<1e-6:out[-1]=(out[-1][0],b,r)
        else:out.append((a,b,r))
    return out


def attach_endpoint(data,records,threshold):
    vals=[]
    for r in data.itertuples(index=False):
        seq=records[(r.cohort,r.recording_id)]; vals.append(sustained(seq,r.onset_sec,360,threshold))
    d=data.copy();d['remaining_sec']=[v[0] for v in vals];d['terminated']=[v[1] for v in vals];d['endpoint_reason']=[v[2] for v in vals];d['T']=d.remaining_sec;d['E']=d.terminated.astype(int)
    return d


def main():
    timeline=read_timelines();raw_records={};merged_records={};rows=[]
    for (cohort,patient,record),g in timeline.groupby(['cohort','patient','record'],sort=True):
        recid=f'{cohort}:{record}';key=(cohort,recid);seq=coalesce(g)
        if key in raw_records:raise ValueError('duplicate record id within cohort')
        raw_records[key]=seq;merged_records[key]=bridge_short_nonaf(seq)
        for a,b,r in merged_records[key]:rows.append(dict(cohort=cohort,patient=patient,record=record,start_sec=a,end_sec=b,dur_sec=b-a,rhythm=r))
    print('records',len(raw_records),'reconstructing intervals',flush=True)
    recon=extension.extract_episodes_from_intervals(pd.DataFrame(rows));recon['b10']=10*recon.w6h_burden;recon['d10']=10*recon.w6h_density
    original=pd.concat([reference('holter',False),reference('zenodo',False)],ignore_index=True)
    natural0=attach_endpoint(original,raw_records,0);natural30=attach_endpoint(original,raw_records,30);naturalr=attach_endpoint(recon,merged_records,30)
    assert np.allclose(natural0.remaining_sec,original.remaining_sec) and np.array_equal(natural0.terminated,original.terminated)
    for d in [natural0,natural30,naturalr]:
        if d.duplicated(['cohort','recording_id','onset_sec']).any():raise ValueError('duplicate onset')
    on=['cohort','recording_id','onset_sec'];ids=natural0[on].merge(naturalr[on],on=on,how='inner',validate='one_to_one')
    a=ids.merge(natural0,on=on,validate='one_to_one');b=ids.merge(natural30,on=on,validate='one_to_one');c=ids.merge(naturalr,on=on,validate='one_to_one')
    assert np.array_equal(a.patient_id,b.patient_id) and np.array_equal(a.patient_id,c.patient_id)
    mask=a.d10.notna()&c.d10.notna();ids=ids.loc[mask].reset_index(drop=True);a=a.loc[mask].reset_index(drop=True);b=b.loc[mask].reset_index(drop=True);c=c.loc[mask].reset_index(drop=True)
    for name,d in [('transition',natural0),('sustained30',natural30),('reconstructed30',naturalr),('matched_transition',a),('matched_sustained30',b),('matched_reconstructed30',c)]:d.to_parquet(PRIVATE/(name+'.parquet'),index=False)
    populations=[]
    for name,d in [('transition',natural0),('sustained30',natural30),('reconstructed30',naturalr),('matched_transition',a),('matched_sustained30',b),('matched_reconstructed30',c)]:
        for population,z in [('Holter',d[d.cohort!='ZENODO']),('Vilnius',d[d.cohort=='ZENODO']),*list(d.groupby('cohort'))]:
            defined=z[z.d10.notna()];populations.append(dict(definition=name,population=population,eligible_episodes=len(z),eligible_patients=z.patient_id.nunique(),density_episodes=len(defined),density_patients=defined.patient_id.nunique(),observed_terminations=int(defined.terminated.sum()),events_60=int(((defined.remaining_sec<=3600)&defined.terminated).sum()),censored_before_60=int(((defined.remaining_sec<3600)&~defined.terminated).sum())))
    pd.DataFrame(populations).to_csv(BASE/'results/episode_flow.csv',index=False)
    print(pd.DataFrame(populations).query("population in ['Holter','Vilnius']").to_string(index=False),flush=True)
if __name__=='__main__':main()
