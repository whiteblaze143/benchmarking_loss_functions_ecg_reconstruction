"""Coverage, unknown-rhythm assignments and longest-gap sensitivities for lookback windows."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(Path(__file__).parent))
builder=importlib.import_module('01_rebuild_timeframe_risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/coverage_assignment_sensitivity.csv'


def unknown_intervals():
    iv=builder.get_intervals()
    iv=iv[iv.rhythm=='unknown'].sort_values('start_sec')
    groups={}
    for key,g in iv.groupby(['cohort','patient','record'],sort=False):
        key=tuple(map(str,key))
        starts=g.start_sec.to_numpy(float);ends=g.end_sec.to_numpy(float)
        merged=[]
        for a,b in zip(starts,ends):
            if merged and a<=merged[-1][1]+1e-6:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        groups[key]=np.asarray(merged,dtype=float)
    return groups


def longest_gaps(d,w,unknown):
    values=[]
    for x in d.itertuples(index=False):
        iv=unknown.get((str(x.cohort),str(x.raw_patient),str(x.record)))
        if iv is None:values.append(0.0);continue
        start=float(x.onset_sec)-w*60;end=float(x.onset_sec)
        right=np.searchsorted(iv[:,0],end,side='left')
        left=np.searchsorted(iv[:,1],start,side='right')
        z=iv[left:right]
        values.append(float(np.max(np.maximum(0,np.minimum(z[:,1],end)-np.maximum(z[:,0],start)))) if len(z) else 0.0)
    return np.asarray(values)


def main():
    unknown=unknown_intervals();rows=[]
    for w in builder.W_MIN:
        d=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_coverage95.parquet')
        d['longest_unknown_sec']=longest_gaps(d,w,unknown)
        for threshold,limit in [('95pct',.05),('97.22pct',.0278),('99pct',.01),('100pct',0)]:
            a=d[d.historical_unknown_fraction<=limit+1e-9]
            for gap,maxgap in [('any',np.inf),('max60s',60),('max300s',300)]:
                b=a[a.longest_unknown_sec<=maxgap+1e-9]
                for assignment,burden,density in [('unknown_as_nonAF','w6h_burden_full_window','w6h_density_unk_as_nonaf'),('unknown_as_AF','w6h_burden_unk_as_af','w6h_density_unk_as_af'),('known_time_concatenation','w6h_burden_known_time','w6h_density_known_concat')]:
                    for cohort,g in b.groupby('cohort'):
                        g=g.copy();g['burden10']=10*pd.to_numeric(g[burden],errors='coerce');g['density10']=10*pd.to_numeric(g[density],errors='coerce')
                        rem=pd.to_numeric(g.remaining_sec,errors='coerce');g['T']=np.minimum(np.maximum(rem,1e-3),3600)
                        g['E']=((g.terminated.astype(bool))&(rem<=3600)).astype(int)
                        x=g[['T','E','patient_id','burden10','density10']].replace([np.inf,-np.inf],np.nan).dropna()
                        out={'W_min':w,'coverage':threshold,'gap':gap,'assignment':assignment,'cohort':cohort,'n_eligible':len(g),'n_patients_eligible':g.patient_id.nunique(),'n_density_defined':len(x),'n_patients_defined':x.patient_id.nunique(),'n_events':int(x.E.sum()),'median_max_unknown_sec':float(g.longest_unknown_sec.median()),'max_unknown_sec':float(g.longest_unknown_sec.max()),'status':'unsupported'}
                        if w==15:out['status']='measurement_only'
                        elif len(x)>=30 and x.patient_id.nunique()>=8 and x.E.sum()>=10 and x.density10.std()>1e-9 and x.burden10.std()>1e-9:
                            try:
                                c=CoxPHFitter(penalizer=1e-4).fit(x,duration_col='T',event_col='E',cluster_col='patient_id',robust=True)
                                coef=float(c.params_.density10);se=float(c.summary.loc['density10','se(coef)'])
                                out.update({'status':'fit','hr_density10':float(np.exp(coef)),'lo_density10':float(np.exp(coef-1.96*se)),'hi_density10':float(np.exp(coef+1.96*se))})
                            except Exception as exc:out.update({'status':'failed','error':type(exc).__name__})
                        rows.append(out)
        pd.DataFrame(rows).to_csv(OUT,index=False)
        print('lookback minutes',w,'rows',len(rows),flush=True)


if __name__=='__main__':main()
