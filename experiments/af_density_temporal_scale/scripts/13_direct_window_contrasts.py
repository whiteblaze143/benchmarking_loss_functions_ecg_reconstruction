"""Paired refitting bootstrap for density coefficients at alternative versus six-hour W."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import warnings

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/direct_window_coefficient_contrasts.csv'


def fit(d):
    cols=['T','E','cohort','b6','bw','d6','dw']
    c=CoxPHFitter(penalizer=1e-4).fit(d[cols],duration_col='T',event_col='E',strata=['cohort'])
    return c.params_


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        d6=pd.read_parquet(PRIVATE/f'riskset_W360_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
        for w in [60,120,180,720,1440,2880]:
            dw=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
            ids=sorted(set(d6.index)&set(dw.index))
            a=d6.loc[ids].copy();b=dw.loc[ids]
            x=pd.DataFrame({'T':np.minimum(a.remaining_sec.to_numpy(float),3600),'E':((a.terminated.to_numpy(bool))&(a.remaining_sec.to_numpy(float)<=3600)).astype(int),
                            'cohort':a.cohort.to_numpy(),'patient_id':a.patient_id.to_numpy(),'b6':10*a.w6h_burden_full_window.to_numpy(float),
                            'bw':10*b.w6h_burden_full_window.to_numpy(float),'d6':10*a.w6h_density.to_numpy(float),'dw':10*b.w6h_density.to_numpy(float)}).replace([np.inf,-np.inf],np.nan).dropna()
            row={'coverage':coverage,'W_min':w,'n_episodes':len(x),'n_patients':x.patient_id.nunique(),'n_events':int(x.E.sum()),'n_cohorts':x.cohort.nunique(),'corr_density':x.d6.corr(x.dw),'status':'unsupported'}
            if len(x)<30 or x.patient_id.nunique()<8 or x.E.sum()<10:
                rows.append(row);continue
            try:
                beta=fit(x);diff=float(beta.dw-beta.d6)
                row.update({'status':'fit','hr_6h':float(np.exp(beta.d6)),'hr_alt':float(np.exp(beta.dw)),'log_hr_difference_alt_minus_6h':diff})
                rng=np.random.default_rng(20261218);cohorts=sorted(x.cohort.unique());samples=[]
                for _ in range(300):
                    parts=[]
                    for c in cohorts:
                        sub=x[x.cohort==c];pts=sub.patient_id.unique();groups=[sub[sub.patient_id==p] for p in pts]
                        parts.extend(groups[j] for j in rng.integers(0,len(groups),len(groups)))
                    try:
                        bb=fit(pd.concat(parts,ignore_index=True));v=float(bb.dw-bb.d6)
                        if np.isfinite(v):samples.append(v)
                    except Exception:pass
                row['bootstrap_valid']=len(samples)
                if len(samples)>=100:row.update({'difference_ci_lo':float(np.quantile(samples,.025)),'difference_ci_hi':float(np.quantile(samples,.975))})
            except Exception as exc:row.update({'status':'failed','error':type(exc).__name__})
            rows.append(row);pd.DataFrame(rows).to_csv(OUT,index=False);print(coverage,w,row['status'],flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
