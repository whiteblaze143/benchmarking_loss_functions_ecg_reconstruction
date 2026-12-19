"""Calibration for each cohort in the three-Holter and held-out-Zenodo predictions."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
P=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/three_holter_oof')
OUT=ROOT/'experiments/af_density_temporal_scale/results/heldout_cohort_calibration.csv'
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
metric=importlib.import_module('01_ipcw_audit_and_reeval')


def main():
    rows=[]
    for f in sorted(P.glob('W*_*.parquet')):
        w,cov=f.stem.split('_');w=int(w[1:]);d=pd.read_parquet(f)
        for (model,arm,cohort),g in d.groupby(['model','arm','cohort']):
            t=g.remaining_sec.to_numpy(float);e=g.terminated.to_numpy(int);p=g.prediction.to_numpy(float)
            if not np.isfinite(p).all():continue
            _,y,weights=metric.corrected_ipcw_B_numpy(t,e,3600)
            cal=metric.eval_cal(y,weights,p)
            rows.append({'W_min':w,'coverage':cov,'model':model,'arm':arm,'heldout_cohort':cohort,
                         'n_episodes':len(g),'n_patients':g.patient_id.nunique(),'n_cases':int(((e==1)&(t<=3600)).sum()),
                         'n_controls':int(((t>3600)|((t==3600)&(e==0))).sum()),'mean_observed':cal['mean_obs'],
                         'mean_predicted':cal['mean_pred'],'calibration_intercept':cal['cal_logit_int'],'calibration_slope':cal['cal_slope'],
                         'status':'fit' if np.isfinite(cal['cal_logit_int']) and np.isfinite(cal['cal_slope']) else 'unsupported'})
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} cohort calibration rows')


if __name__=='__main__':main()
