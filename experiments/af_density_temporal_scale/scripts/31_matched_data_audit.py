"""Check cross-window identity and outcomes without exporting episode-level data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
P=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/matched_data_integrity.csv'


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        ref=pd.read_parquet(P/f'riskset_W360_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
        for w in [15,30,60,120,180,360,720,1440,2880,4320,5760,7200]:
            d=pd.read_parquet(P/f'riskset_W{w}_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
            ids=sorted(set(ref.index)&set(d.index));a=ref.loc[ids];b=d.loc[ids]
            checks={'cohort':bool((a.cohort.to_numpy()==b.cohort.to_numpy()).all()),'patient':bool((a.patient_id.to_numpy()==b.patient_id.to_numpy()).all()),
                    'onset':np.allclose(a.onset_sec,b.onset_sec),'remaining_time':np.allclose(a.remaining_sec,b.remaining_sec),
                    'termination':bool((a.terminated.to_numpy()==b.terminated.to_numpy()).all())}
            rows.append({'coverage':coverage,'dimension':'lookback','value_min':w,'n_matched':len(ids),'all_pass':all(checks.values()),'failed':';'.join(k for k,v in checks.items() if not v)})
        earliest=pd.read_parquet(P/f'riskset_W360_L1_H60_{coverage}.parquet').set_index('episode_id',drop=False)
        for landmark in [1,3,6,15,30,60,120]:
            d=pd.read_parquet(P/f'riskset_W360_L{landmark}_H60_{coverage}.parquet').set_index('episode_id',drop=False)
            ids=sorted(set(d.index)&set(earliest.index));sub=d.loc[ids];prior=earliest.loc[ids]
            subset=set(d.index).issubset(set(earliest.index))
            same=np.allclose(sub.onset_sec,prior.onset_sec) and np.allclose(sub.w6h_burden_full_window,prior.w6h_burden_full_window) and np.allclose(sub.w6h_density,prior.w6h_density,equal_nan=True)
            rows.append({'coverage':coverage,'dimension':'landmark','value_min':landmark,'n_matched':len(ids),'all_pass':bool(subset and same),'failed':';'.join(k for k,v in [('nested_risk_set',subset),('past_features_match',same)] if not v)})
        for h in [15,30,60,120,240,360,720,1440]:
            d=pd.read_parquet(P/f'riskset_W360_L6_H{h}_{coverage}.parquet').set_index('episode_id',drop=False)
            ids=sorted(set(d.index)&set(ref.index));g=d.loc[ids];r=ref.loc[ids]
            same=set(d.index)==set(ref.index) and np.allclose(g.remaining_sec,r.remaining_sec) and bool((g.terminated.to_numpy()==r.terminated.to_numpy()).all())
            labels=((g.terminated.astype(bool))&(g.remaining_sec<=h*60)).astype(int)
            correct=bool((labels.to_numpy()==g.event_60m.astype(int).to_numpy()).all())
            rows.append({'coverage':coverage,'dimension':'horizon','value_min':h,'n_matched':len(ids),'all_pass':bool(same and correct),'failed':';'.join(k for k,v in [('same_population_and_followup',same),('horizon_outcomes',correct)] if not v)})
    result=pd.DataFrame(rows);result.to_csv(OUT,index=False)
    print(f'{result.all_pass.sum()}/{len(result)} cross-risk-set checks passed')
    if not result.all_pass.all():
        print(result[~result.all_pass].to_string(index=False));raise RuntimeError('cross-risk-set audit failed')


if __name__=='__main__':main()
