"""Exploratory predictable density-by-elapsed-duration Cox interaction."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/dynamic_density_interaction.csv'
BOUNDS=np.array([1,3,6,15,30,60,120,240,360,720,1440],dtype=float)


def expand(d):
    rows=[]
    for x in d.itertuples(index=False):
        dur=float(x.dur_sec)/60;end=min(dur,1440)
        for start,stop in zip(BOUNDS[:-1],BOUNDS[1:]):
            if start>=end:break
            stop=min(stop,end)
            if stop<=start:continue
            density=float(x.w6h_density)*10
            rows.append({'episode':str(x.episode_id),'patient':str(x.patient_id),'cohort':str(x.cohort),'start':start,'stop':stop,
                         'event':int(bool(x.terminated) and dur<=1440 and abs(stop-dur)<1e-7),
                         'burden10':10*float(x.w6h_burden_full_window),'density10':density,
                         # Updating only at predetermined interval starts uses current and past time.
                         'density_logelapsed':density*np.log1p(start/6)})
    return pd.DataFrame(rows)


def fit(x):
    c=CoxTimeVaryingFitter(penalizer=.001)
    c.fit(x[['episode','cohort','start','stop','event','burden10','density10','density_logelapsed']],
          id_col='episode',start_col='start',stop_col='stop',event_col='event',strata=['cohort'])
    return c


def main():
    rows=[]
    for cov in ['strict100','coverage95']:
        d=pd.read_parquet(PRIVATE/f'riskset_W360_L1_H60_{cov}.parquet');d=d[d.w6h_density.notna()].copy()
        x=expand(d)
        row={'coverage':cov,'n_episodes':len(d),'n_patients':d.patient_id.nunique(),'n_events_by_24h':int(x.event.sum()),'start_min':1,'cap_min':1440,'status':'unsupported'}
        if len(d)<50 or d.patient_id.nunique()<10 or x.event.sum()<20:rows.append(row);continue
        try:
            model=fit(x);b=float(model.params_.density_logelapsed)
            rng=np.random.default_rng(20261219);cohorts=sorted(x.cohort.unique());boots=[]
            for rep in range(100):
                parts=[]
                for cohort in cohorts:
                    z=x[x.cohort==cohort];patients=z.patient.unique();groups=[z[z.patient==p] for p in patients]
                    for copy_id,j in enumerate(rng.integers(0,len(patients),len(patients))):
                        p=groups[j].copy();p['episode']=p['episode']+'#'+str(copy_id);parts.append(p)
                try:
                    v=float(fit(pd.concat(parts,ignore_index=True)).params_.density_logelapsed)
                    if np.isfinite(v):boots.append(v)
                except Exception:pass
                if (rep+1)%20==0:print(cov,'bootstrap',rep+1,'valid',len(boots),flush=True)
            row.update({'status':'fit','interaction_log_hr':b,'interaction_hr':np.exp(b),'bootstrap_valid':len(boots),
                        'interaction_hr_ci_lo':np.exp(np.quantile(boots,.025)) if len(boots)>=60 else np.nan,
                        'interaction_hr_ci_hi':np.exp(np.quantile(boots,.975)) if len(boots)>=60 else np.nan})
        except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
        rows.append(row);pd.DataFrame(rows).to_csv(OUT,index=False)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
