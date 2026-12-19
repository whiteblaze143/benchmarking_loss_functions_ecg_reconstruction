"""Audit original stage-one interval coverage and beat-harmonized AF precedence."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, urllib.request, collections
import numpy as np
import pandas as pd
import wfdb

BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
OLD=Path('/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0')
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local');PRIVATE.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
import importlib
ext=importlib.import_module('02_build_four_cohort_manifests')


def partition(raw,af,unknown_first):
    start=float(raw.start_sec.min());end=float(raw.end_sec.max()); boundary=0.
    if len(af) and bool(af.iloc[-1].boundary_censored_end):
        newend=float(af.iloc[-1].offset_sec);boundary=max(0.,end-newend);end=newend
    points=sorted({start,end}|{max(start,min(end,float(v))) for v in raw.start_sec}|{max(start,min(end,float(v))) for v in raw.end_sec}|{max(start,min(end,float(v))) for v in af.onset_sec}|{max(start,min(end,float(v))) for v in af.offset_sec})
    intervals=[];overlap=uncovered=af_diff=0.;raw_overlap=raw_gap=0.
    for a,b in zip(points[:-1],points[1:]):
        if b<=a:continue
        mid=(a+b)/2;active=raw[(raw.start_sec<=mid)&(raw.end_sec>mid)];n=len(active)
        is_af=bool(((af.onset_sec<=mid)&(af.offset_sec>mid)).any());unknown=bool((active.rhythm=='unknown').any())
        overlap+=(b-a)*int(is_af and unknown);uncovered+=(b-a)*int(n==0 and not is_af);raw_overlap+=(b-a)*int(n>1);raw_gap+=(b-a)*int(n==0)
        raw_af=bool((active.rhythm=='AF').any());af_diff+=(b-a)*int(raw_af!=is_af)
        rhythm='unknown' if unknown_first and (unknown or n==0) else 'AF' if is_af else 'unknown' if unknown else 'nonAF'
        if intervals and intervals[-1][2]==rhythm:intervals[-1]=(intervals[-1][0],b,rhythm)
        else:intervals.append((a,b,rhythm))
    stats=dict(unknown_af_overlap_sec=overlap,uncovered_assigned_nonaf_sec=uncovered,raw_overlap_sec=raw_overlap,raw_gap_sec=raw_gap,af_disagreement_sec=af_diff,boundary_truncation_sec=boundary)
    return intervals,stats


def download(record):
    path=PRIVATE/(record+'.qrs')
    if not path.exists():
        url=f'https://physionet.org/files/ltafdb/1.0.0/{record}.qrs'
        with urllib.request.urlopen(url,timeout=45) as stream:path.write_bytes(stream.read())
    return path.stat().st_size


def marker_comparison(runs):
    source=Path('/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference');records=sorted(p.stem for p in source.glob('*.hea') if p.stem.isdigit() and int(p.stem)<=75)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(download,records))
    rows=[]
    for record in records:
        ann=wfdb.rdann(str(PRIVATE/record),'qrs');ref=np.asarray(ann.sample)[np.asarray(ann.symbol)=='T']/128.
        z=runs[(runs.cohort=='LTAFDB')&(runs.record.astype(str)==record)&(~runs.boundary_censored_end)];candidate=z.offset_sec.to_numpy()
        for limit in [1,5,10,30]:
            # Greedy one-to-one nearest matching; each marker and reconstructed event used at most once.
            pairs=sorted((abs(x-y),i,j) for i,x in enumerate(ref) for j,y in enumerate(candidate) if abs(x-y)<=limit);used_ref=set();used_candidate=set()
            for delta,i,j in pairs:
                if i not in used_ref and j not in used_candidate:used_ref.add(i);used_candidate.add(j)
            rows.append(dict(tolerance_sec=limit,reference_markers=len(ref),reconstructed_events=len(candidate),matched=len(used_ref),unmatched_reference=len(ref)-len(used_ref),unmatched_reconstructed=len(candidate)-len(used_candidate)))
    pd.DataFrame(rows).groupby('tolerance_sec',as_index=False).sum().assign(records=len(records)).to_csv(OUT/'ltafdb_termination_marker_matching.csv',index=False)
    return len(records)


def main():
    raw=pd.read_parquet(OLD/'stage1/rhythm_intervals.parquet');runs=pd.read_parquet(OLD/'stage2/runs_g0.parquet');groups={key:g.sort_values('onset_sec') for key,g in runs.groupby(['cohort','patient','record'])};rows=[];strict=[];normal=[]
    for key,g in raw.groupby(['cohort','patient','record']):
        g=g.sort_values('start_sec');af=groups.get(key,runs.iloc[:0]);base,stats=partition(g,af,False);cons,_=partition(g,af,True);rows.append(dict(cohort=key[0],records=1,raw_intervals=len(g),af_runs=len(af),**stats))
        for rhythm,target in [(base,normal),(cons,strict)]:
            target.extend(dict(cohort=key[0],patient=key[1],record=key[2],start_sec=s,end_sec=e,dur_sec=e-s,rhythm=r) for s,e,r in rhythm)
    result=pd.DataFrame(rows).groupby('cohort',as_index=False).sum();result.to_csv(OUT/'harmonization_overlap_summary.csv',index=False)
    taxonomy=raw.groupby(['cohort','rhythm','rhythm_class','rhythm_native'],dropna=False).agg(intervals=('dur_sec','size'),duration_hours=('dur_sec',lambda x:x.sum()/3600)).reset_index();taxonomy.to_csv(OUT/'raw_rhythm_taxonomy.csv',index=False)
    for label,values in [('af_precedence',normal),('unknown_precedence',strict)]:
        d=ext.extract_episodes_from_intervals(pd.DataFrame(values));d.to_parquet(PRIVATE/f'holter_{label}.parquet',index=False)
    a=pd.read_parquet(PRIVATE/'holter_af_precedence.parquet');b=pd.read_parquet(PRIVATE/'holter_unknown_precedence.parquet');ids_a=set(a.episode_id);ids_b=set(b.episode_id)
    pd.DataFrame([dict(af_precedence_episodes=len(a),unknown_precedence_episodes=len(b),common=len(ids_a&ids_b),af_only=len(ids_a-ids_b),unknown_only=len(ids_b-ids_a),af_patients=a.patient_id.nunique(),unknown_patients=b.patient_id.nunique())]).to_csv(OUT/'unknown_precedence_eligibility.csv',index=False)
    print(result.to_string(index=False),flush=True);print('Extracted eligible sets',len(a),len(b),flush=True)
    print('Manual-marker files',marker_comparison(runs),flush=True)

if __name__=='__main__':main()
