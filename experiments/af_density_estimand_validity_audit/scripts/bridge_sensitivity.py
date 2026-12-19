"""Chronological, gap-constrained bridging of unknown intervals bounded by AF."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];OUT=BASE/'results'
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import counts
from timelines import read_timelines,coalesce,extension
from window_audit import PRIVATE,prepare,fit_density,density_of


def bridge(seq,onset,window,cap):
    begin=onset-window;spans=[];bridged=0
    for i,(s,e,r) in enumerate(seq):
        if e<=begin:continue
        if s>=onset:break
        is_bridge=r=='unknown' and e-s<=cap and i>0 and i+1<len(seq) and seq[i-1][2]==seq[i+1][2]=='AF'
        if r=='AF' or is_bridge:
            a=max(s,begin)-begin;b=min(e,onset)-begin
            if b>a:spans.append((a,b));bridged+=int(is_bridge)
    burden,density,runs,share,recency=density_of(spans,window)
    return burden,density,runs,share,recency,bridged


def main():
    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');raw=raw[(raw.window_hours.isin([6,24]))&(raw.coverage>=.95-1e-9)].copy();timeline=read_timelines();records={(c,f'{c}:{r}'):coalesce(g) for (c,r),g in timeline.groupby(['cohort','record'])};rows=[]
    for cap in [30,60,120,300,600,np.inf]:
        v=[bridge(records[(r.cohort,r.recording_id)],r.onset_sec,r.window_hours*3600,cap) for r in raw.itertuples()]
        d=raw.copy();p=pd.DataFrame(v,columns=['burden_new','density_new','runs_new','share_new','recency_new','bridged']);d=pd.concat([d.reset_index(drop=True),p],axis=1);d['b10']=10*d.burden_new;d['d10']=10*d.density_new;d['T']=d.remaining_sec;d['E']=d.terminated.astype(int)
        for coverage in [1.,.99,.95]:
            for w in [6,24]:
                z=d[(d.coverage>=coverage-1e-9)&(d.window_hours==w)]
                for pop,x in [('Holter',z[z.cohort!='ZENODO']),('ZENODO',z[z.cohort=='ZENODO'])]:
                    x=x[x.d10.notna()];rows.append(dict(population=pop,coverage=coverage,window_hours=w,bridge_cap_sec=cap if np.isfinite(cap) else 'unrestricted',episodes=len(x),patients=x.patient_id.nunique(),episodes_bridged=int((x.bridged>0).sum()),median_density=x.density_new.median(),median_burden=x.burden_new.median(),**fit_density(x,['d10','b10'])))
        print('bridge cap',cap,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'gap_constrained_bridging.csv',index=False)

if __name__=='__main__':main()
