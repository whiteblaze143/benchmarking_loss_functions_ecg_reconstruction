"""Conditional Kaplan-Meier termination probability at 60 minutes by landmark."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
OUT=ROOT/'experiments/af_density_temporal_scale/results/landmark_kaplan_meier.csv'


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        for landmark in [1,3,6,15,30,60,120]:
            d=pd.read_parquet(PRIVATE/f'riskset_W360_L{landmark}_H60_{coverage}.parquet')
            for cohort,g in d.groupby('cohort'):
                km=KaplanMeierFitter().fit(np.maximum(g.remaining_sec.to_numpy(float),1e-3),event_observed=g.terminated.to_numpy(int))
                s=float(km.predict(3600));ci=km.confidence_interval_survival_function_.loc[lambda z:z.index<=3600].iloc[-1]
                rows.append({'coverage':coverage,'landmark_min':landmark,'cohort':cohort,'n_episodes':len(g),'n_patients':g.patient_id.nunique(),
                             'n_events_60m':int(((g.terminated==1)&(g.remaining_sec<=3600)).sum()),'km_termination_60m':1-s,
                             'km_termination_lo':1-float(ci.iloc[1]),'km_termination_hi':1-float(ci.iloc[0])})
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'wrote {len(rows)} landmark/cohort rows; standard KM intervals do not account for repeated episodes')


if __name__=='__main__':main()
