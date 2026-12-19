"""Cohort-level lookback measurement, concentration and feature correlations."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/measurement_audit.csv'
WINDOWS=[15,30,60,120,180,360,720,1440,2880,4320,5760,7200]


def q(s,v):
    s=pd.to_numeric(s,errors='coerce').dropna()
    return float(s.quantile(v)) if len(s) else np.nan


def main():
    rows=[]
    for coverage in ['strict100','coverage99','coverage9722','coverage95']:
        for w in WINDOWS:
            d=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet')
            for cohort,g in d.groupby('cohort'):
                dens=pd.to_numeric(g.w6h_density,errors='coerce');burden=pd.to_numeric(g.w6h_burden_full_window,errors='coerce')
                valid=dens.notna();ng=int(valid.sum());pt=g.patient_id.value_counts()
                row={'coverage':coverage,'W_min':w,'cohort':cohort,'n_recordings':g.recording_id.nunique(),'n_patients':g.patient_id.nunique(),'n_episodes':len(g),'n_density_defined':ng,
                     'n_prior_runs_zero':int((g.w6h_runs==0).sum()),'n_density_ceiling':int((dens>=1-1e-8).sum()),'n_single_run':int(((g.w6h_runs==1)&valid).sum()),
                     'n_one_run_ceiling':int(((g.w6h_runs==1)&valid&(dens>=1-1e-8)).sum()),'density_median':q(dens,.5),'density_q1':q(dens,.25),'density_q3':q(dens,.75),
                     'burden_median':q(burden,.5),'burden_q1':q(burden,.25),'burden_q3':q(burden,.75),'recording_hours_median':q((g.recording_end-g.recording_start)/3600,.5),
                     'recording_hours_q1':q((g.recording_end-g.recording_start)/3600,.25),'recording_hours_q3':q((g.recording_end-g.recording_start)/3600,.75),
                     'known_coverage_median':q(g.historical_coverage,.5),'prior_runs_median':q(g.w6h_runs,.5),'largest_patient_episode_fraction':float(pt.iloc[0]/len(g)),
                     'top3_patients_episode_fraction':float(pt.iloc[:3].sum()/len(g))}
                for label,col in [('burden','w6h_burden_full_window'),('runs','w6h_runs'),('recency','w6h_recency_sec'),('previous_duration','exact_last_af_dur_sec'),('longest_share','w6h_longest_share')]:
                    z=pd.DataFrame({'density':dens,'feature':pd.to_numeric(g[col],errors='coerce')}).dropna()
                    row[f'corr_density_{label}']=float(z.corr().iloc[0,1]) if len(z)>=3 and z.density.nunique()>1 and z.feature.nunique()>1 else np.nan
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} measurement rows')


if __name__=='__main__':main()
