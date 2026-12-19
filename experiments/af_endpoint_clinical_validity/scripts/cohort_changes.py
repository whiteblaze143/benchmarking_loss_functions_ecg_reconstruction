"""Summarize endpoint time or status changes on the original populations."""
from pathlib import Path
import pandas as pd
BASE=Path(__file__).resolve().parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
a=pd.read_parquet(PRIVATE/'transition.parquet');b=pd.read_parquet(PRIVATE/'sustained30.parquet').set_index('episode_id');a=a[a.d10.notna()].join(b[['remaining_sec','terminated']],on='episode_id',rsuffix='_30',validate='one_to_one');a['changed']=(a.remaining_sec!=a.remaining_sec_30)|(a.terminated!=a.terminated_30)
summary=a.groupby('cohort').agg(episodes=('changed','size'),patients=('patient_id','nunique'),endpoint_changed=('changed','sum')).reset_index();summary.to_csv(BASE/'results/endpoint_change_by_cohort.csv',index=False);print(summary.to_string(index=False))

q=pd.read_parquet(PRIVATE/'sustained30.parquet');q=q[q.d10.notna()];reasons=q.groupby(['cohort','endpoint_reason'],as_index=False).agg(episodes=('terminated','size'),patients=('patient_id','nunique'));reasons.to_csv(BASE/'results/endpoint_reason_counts.csv',index=False)
