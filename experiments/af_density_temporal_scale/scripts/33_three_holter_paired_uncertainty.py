"""Patient-bootstrap paired macro and Zenodo contrasts on saved private OOF predictions."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/three_holter_oof')
OUT=ROOT/'experiments/af_density_temporal_scale/results/three_holter_paired_uncertainty.csv'
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
metric=importlib.import_module('01_ipcw_audit_and_reeval')
HOLTER=['IRIDIA','LTAFDB','SHDB']
CONTRASTS=[('A2_Burden_Density','A1_Burden'),('A4_ConvHistory_Density','A3_ConvHistory'),('A6_Pers_Density','A5_ConvHistory_Pers'),
           ('fixed6h_A5_plus_W_burden_density','fixed6h_A5_plus_W_burden')]


def calc(t,e,p0,p1):
    _,y,w=metric.corrected_ipcw_B_numpy(t,e,3600)
    a0,b0,_=metric.fast_weighted_auroc_and_briers(y,w,p0)
    a1,b1,_=metric.fast_weighted_auroc_and_briers(y,w,p1)
    return a1-a0,b1-b0


def main():
    rows=[]
    for file in sorted(PRIVATE.glob('W*_*.parquet')):
        w,cov=file.stem.split('_');w=int(w[1:]);d=pd.read_parquet(file)
        for model in ['M03_RegDiscreteLogit','M17_LogisticHazard']:
            for a1,a0 in CONTRASTS:
                z=d[d.model==model]
                one=z[z.arm==a1][['episode_id','cohort','patient_id','remaining_sec','terminated','prediction']].rename(columns={'prediction':'p1'})
                zero=z[z.arm==a0][['episode_id','prediction']].rename(columns={'prediction':'p0'})
                paired=one.merge(zero,on='episode_id',how='inner',validate='one_to_one')
                for population,cohorts in [('three_holter_macro',HOLTER),('heldout_ZENODO',['ZENODO'])]:
                    x=paired[paired.cohort.isin(cohorts)].reset_index(drop=True)
                    base={'coverage':cov,'W_min':w,'model':model,'contrast':a1+' minus '+a0,'population':population,'n_episodes':len(x),'n_patients':x.patient_id.nunique()}
                    if set(x.cohort)!=set(cohorts):rows.append({**base,'status':'unsupported'});continue
                    groups={}
                    for c in cohorts:
                        g=x[x.cohort==c];pts=g.patient_id.to_numpy();ids=np.unique(pts)
                        groups[c]=(g.remaining_sec.to_numpy(float),g.terminated.to_numpy(int),g.p0.to_numpy(float),g.p1.to_numpy(float),[np.flatnonzero(pts==i) for i in ids])
                    deltas=np.array([calc(*groups[c][:4]) for c in cohorts])
                    if not np.isfinite(deltas).all():rows.append({**base,'status':'unsupported'});continue
                    rng=np.random.default_rng(20261219);draws=[]
                    for _ in range(500):
                        values=[]
                        for c in cohorts:
                            t,e,p0,p1,by=groups[c]
                            idx=np.concatenate([by[j] for j in rng.integers(0,len(by),len(by))])
                            values.append(calc(t[idx],e[idx],p0[idx],p1[idx]))
                        if np.isfinite(values).all():draws.append(np.mean(values,axis=0))
                    arr=np.asarray(draws);row={**base,'status':'fit','delta_auc':float(deltas[:,0].mean()),'delta_brier':float(deltas[:,1].mean()),'n_boot_valid':len(draws)}
                    if len(draws)>=100:
                        row.update({'auc_ci_lo':float(np.quantile(arr[:,0],.025)),'auc_ci_hi':float(np.quantile(arr[:,0],.975)),
                                    'brier_ci_lo':float(np.quantile(arr[:,1],.025)),'brier_ci_hi':float(np.quantile(arr[:,1],.975))})
                    rows.append(row)
        pd.DataFrame(rows).to_csv(OUT,index=False)
        print(file.name,'rows',len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
