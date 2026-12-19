"""Read canonical timelines and extract strict index eligibility independently."""
import importlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, OUT, reference

extension = importlib.import_module('02_build_four_cohort_manifests')
from density_fast import exact_density

DATA = Path('/data/mithunmanivannan/datasets/zenodo_23921320')
PRIVATE = DATA / 'final_clinical_inference_local'
PRIVATE.mkdir(exist_ok=True)
ORIGINAL = Path(os.environ.get('AF_HOLTER_SOURCE','/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction')) / 'experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0'


def read_timelines():
    cache=PRIVATE/'canonical_timelines.parquet'
    if cache.exists():return pd.read_parquet(cache)
    raw=pd.read_parquet(ORIGINAL/'stage1/rhythm_intervals.parquet')
    runs=pd.read_parquet(ORIGINAL/'stage2/runs_g0.parquet')
    holter=extension.build_holter_harmonized_intervals(raw,runs)
    zen=pd.read_parquet(DATA/'viability_audit_local/rhythm_intervals_gap10s.parquet').assign(cohort='ZENODO')
    cols=['cohort','patient','record','start_sec','end_sec','dur_sec','rhythm']
    table=pd.concat([holter[cols],zen[cols]],ignore_index=True)
    table.to_parquet(cache,index=False)
    return table


def coalesce(g):
    merged=[]
    for s,e,r in g.sort_values('start_sec')[['start_sec','end_sec','rhythm']].itertuples(index=False,name=None):
        if merged and abs(s-merged[-1][1])<1e-5 and r==merged[-1][2]:merged[-1]=(merged[-1][0],e,r)
        else:merged.append((s,e,r))
    return merged


def runs_for_record(g):
    intervals=coalesce(g)
    for i,(s,e,r) in enumerate(intervals):
        if r!='AF':continue
        before=intervals[i-1] if i else None
        after=intervals[i+1] if i+1<len(intervals) else None
        observed=before is not None and before[2]=='nonAF' and abs(before[1]-s)<1e-5
        termination=after is not None and after[2]=='nonAF' and abs(after[0]-e)<1e-5
        reason='observed_termination' if termination else 'unknown_gap' if after is not None else 'recording_end_or_boundary'
        yield dict(onset=s,offset=e,observed_onset=observed,terminated=termination,reason=reason,duration=e-s)


def history(intervals,start,end):
    parts=[]
    for s,e,r in intervals:
        s,e=max(s,start),min(e,end)
        if e>s:parts.append((s-start,e-start,r))
    return parts


def history_values(parts,window):
    af=extension.merge_intervals([(s,e) for s,e,r in parts if r=='AF'])
    known=sum(e-s for s,e,r in parts if r!='unknown')
    af_seconds=sum(e-s for s,e in af)
    return known,af_seconds,exact_density(af,window) if 0<af_seconds<window else np.nan,len(af)


def audit():
    timeline=read_timelines(); rows=[]; eligible=[]
    for (cohort,patient,record),g in timeline.groupby(['cohort','patient','record']):
        intervals=coalesce(g); rec_start=intervals[0][0]; rec_end=intervals[-1][1]
        row=dict(cohort=cohort,recordings=1,monitoring_hours=(rec_end-rec_start)/3600,interpretable_hours=sum(e-s for s,e,r in intervals if r!='unknown')/3600,annotated_af_runs=0,observed_onset=0,lasting_gt_360=0,six_hours_available=0,six_hours_known=0,preceding_af=0,density_defined=0,terminated=0,censored_unknown=0,censored_boundary=0)
        for run in runs_for_record(g):
            row['annotated_af_runs']+=1
            if not run['observed_onset']:continue
            row['observed_onset']+=1
            if run['duration']<=360:continue
            row['lasting_gt_360']+=1
            t=run['onset']
            if t-rec_start<21600-1e-6:continue
            row['six_hours_available']+=1
            known,af,density,n=history_values(history(intervals,t-21600,t),21600)
            if known<21600-2.16e-5:continue
            row['six_hours_known']+=1; row['preceding_af']+=int(af>1e-8);row['density_defined']+=int(np.isfinite(density))
            if run['terminated']:row['terminated']+=1
            elif run['reason']=='unknown_gap':row['censored_unknown']+=1
            else:row['censored_boundary']+=1
            eligible.append(dict(cohort=cohort,patient_id=f'{cohort}:{patient}',recording_id=f'{cohort}:{record}',onset_sec=t,remaining_sec=run['duration']-360,terminated=run['terminated'],w6h_burden=af/21600,w6h_density=density))
        rows.append(row)
    r=pd.DataFrame(rows).groupby('cohort').sum(numeric_only=True).reset_index()
    r['monitored_patients']=r.cohort.map(timeline.groupby('cohort').patient.nunique())
    compare=pd.DataFrame(eligible)
    for cohort,d in compare.groupby('cohort'):
        i=r.cohort==cohort;r.loc[i,'eligible_patients']=d.patient_id.nunique();r.loc[i,'defined_patients']=d.loc[d.w6h_density.notna(),'patient_id'].nunique();r.loc[i,'zero_burden_patients']=d.loc[d.w6h_burden==0,'patient_id'].nunique()
    locked=pd.concat([reference('holter',False),reference('zenodo',False)],ignore_index=True)
    merged=compare.merge(locked,on=['cohort','patient_id','recording_id','onset_sec'],suffixes=('_new','_locked'),how='outer',indicator=True)
    differences=[]
    for cohort,g in merged.groupby('cohort'):
        common=g[g._merge=='both']
        max_b=(common.w6h_burden_new-common.w6h_burden_locked).abs().max();max_d=(common.w6h_density_new-common.w6h_density_locked).abs().max()
        differences.append(dict(cohort=cohort,matched=len(common),only_rebuilt=int((g._merge=='left_only').sum()),only_locked=int((g._merge=='right_only').sum()),max_burden_difference=max_b,max_density_difference=max_d,outcome_mismatches=int((common.terminated_new!=common.terminated_locked).sum()),max_duration_difference=(common.remaining_sec_new-common.remaining_sec_locked).abs().max()))
    r.to_csv(OUT/'cohort_flow.csv',index=False);pd.DataFrame(differences).to_csv(OUT/'cohort_reconstruction_parity.csv',index=False)
    print(r.to_string(index=False),flush=True);print(pd.DataFrame(differences).to_string(index=False),flush=True)


if __name__=='__main__':audit()
