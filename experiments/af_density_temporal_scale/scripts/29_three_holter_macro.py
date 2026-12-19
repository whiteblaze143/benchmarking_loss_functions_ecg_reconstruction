"""Aggregate three Holter held-out folds only when all cohort scores are available."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'experiments/af_density_temporal_scale/results'


def main():
    d=pd.read_csv(R/'three_holter_window_validation.csv')
    h=d[d.heldout_cohort.isin(['IRIDIA','LTAFDB','SHDB'])]
    rows=[]
    for key,g in h.groupby(['coverage','W_min','model','arm'],dropna=False):
        if pd.isna(key[2]) or pd.isna(key[3]):continue
        g=g.drop_duplicates('heldout_cohort')
        valid=set(g.heldout_cohort)=={'IRIDIA','LTAFDB','SHDB'} and np.isfinite(g.auroc_ipcw).all() and np.isfinite(g.brier_ipcw).all()
        rows.append({'coverage':key[0],'W_min':key[1],'model':key[2],'arm':key[3],
                     'n_episodes':int(g.n_test.sum()),'n_patients':int(g.n_test_patients.sum()),'n_valid_cohorts':int(g.auroc_ipcw.notna().sum()),
                     'macro_auroc_three_holter':float(g.auroc_ipcw.mean()) if valid else np.nan,
                     'macro_brier_three_holter':float(g.brier_ipcw.mean()) if valid else np.nan,
                     'status':'fit' if valid else 'unsupported'})
    pd.DataFrame(rows).to_csv(R/'three_holter_macro.csv',index=False)
    print(f'wrote {len(rows)} three-Holter macro rows')


if __name__=='__main__':main()
