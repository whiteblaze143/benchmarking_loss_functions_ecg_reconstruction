"""Recompute locked beat-harmonized benchmark from real canonical timelines."""
from pathlib import Path
import pandas as pd
import numpy as np
from af_audit.loaders import RecordingRecord
from run_real_data_audit import build_episode_table

OUT=Path('outputs/audit_v2');DATA=Path('/data/mithunmanivannan/datasets/zenodo_23921320')


def records():
 t=pd.read_parquet(DATA/'final_clinical_inference_local/canonical_timelines.parquet');t=t[t.cohort!='ZENODO'];out=[]
 for (c,p,r),g in t.groupby(['cohort','patient','record'],sort=True):
  g=g.sort_values('start_sec');iv=g[['start_sec','end_sec','rhythm']].rename(columns={'start_sec':'start_s','end_sec':'end_s','rhythm':'state'}).copy();iv['state']=iv.state.map({'AF':'AF','nonAF':'NON_AF','unknown':'UNKNOWN'})
  if iv.state.isna().any():raise ValueError('unmapped source rhythm')
  # Keep cohort-specific patient IDs and no cross-record chronology assumptions.
  rec=RecordingRecord({'IRIDIA':'IRIDIA-AF','SHDB':'SHDB-AF','LTAFDB':'LTAFDB'}[c],f'{c}_{r}',f'{c}_{p}',float(g.end_sec.max()),iv)
  out.append(rec)
 return out


def main():
 rec=records();print('loaded real canonical records',len(rec),flush=True);parts=[]
 for cohort in ['IRIDIA-AF','LTAFDB','SHDB-AF']:
  x=build_episode_table([r for r in rec if r.cohort==cohort],tau_s=0.);parts.append(x);print(cohort,'eligible',len(x),'patients',x.patient_id.nunique(),'defined',int(x.density_defined.sum()),flush=True)
 d=pd.concat(parts,ignore_index=True);d.to_parquet(OUT/'canonical_replayed_episode_table.parquet',index=False);locked=pd.read_parquet(DATA/'four_cohort_extension_local/manifest_holter_3cohort.parquet').copy()
 d['c']=d.cohort.map({'IRIDIA-AF':'IRIDIA','SHDB-AF':'SHDB','LTAFDB':'LTAFDB'});d['rec']=d.apply(lambda x:x.record_id[len(x.c)+1:],axis=1);locked['rec']=locked.record.astype(str);left=d.merge(locked,left_on=['c','rec','onset_s'],right_on=['cohort','rec','onset_sec'],how='outer',indicator=True,suffixes=('_new','_locked'),validate='one_to_one')
 rows=[]
 for c in ['IRIDIA','LTAFDB','SHDB']:
  g=left[(left.c==c)|(left.cohort_locked==c)];both=g[g._merge=='both'];
  rows.append(dict(cohort=c,replayed=int((g._merge!='right_only').sum()),locked=int((g._merge!='left_only').sum()),common=len(both),only_replayed=int((g._merge=='left_only').sum()),only_locked=int((g._merge=='right_only').sum()),max_burden_diff=float((both.burden-both.w6h_burden).abs().max()),max_density_diff=float((both.density-both.w6h_density).abs().max()),outcome_mismatches=int((both.terminated_new.astype(bool)!=both.terminated_locked.astype(bool)).sum()),max_remaining_diff=float((both.resid_s-both.remaining_sec).abs().max())))
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'canonical_episode_parity.csv',index=False);print(summary.to_string(index=False),flush=True)
if __name__=='__main__':main()
