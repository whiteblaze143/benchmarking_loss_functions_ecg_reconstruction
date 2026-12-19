"""Aggregate cohort counts of endpoint changes without exporting episode data."""
import sys
import pandas as pd
sys.path.insert(0,'experiments/af_density_final_clinical_inference/scripts')
from common import reference

z=reference('holter');p='/data/mithunmanivannan/datasets/zenodo_23921320/estimand_validity_local/frozen_endpoints.parquet';a=pd.read_parquet(p)
x=a[a.confirmation==0].set_index('episode_id');y=a[a.confirmation==30].set_index('episode_id')
d=z[['episode_id','cohort']].set_index('episode_id').join(x[['remaining_sec','terminated']]).join(y[['remaining_sec','terminated']],rsuffix='_30')
d['changed']=(d.remaining_sec!=d.remaining_sec_30)|(d.terminated!=d.terminated_30)
print(d.groupby('cohort').changed.agg(['sum','count']).to_string())
