"""Patient-level support summarized only as cohort counts."""
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local');rows=[]
for definition in ['transition','sustained30','reconstructed30']:
 d=pd.read_parquet(PRIVATE/('matched_'+definition+'.parquet'))
 for pop,z in [('Holter',d[d.cohort!='ZENODO']),('Vilnius',d[d.cohort=='ZENODO'])]:
  count=variable=both=0
  for _,g in z.groupby('patient_id'):
   count+=int(len(g)>1);has_variation=len(g)>1 and g.d10.max()-g.d10.min()>1e-8;variable+=int(has_variation)
   event=(g.terminated&(g.remaining_sec<=3600)).any();control=(g.remaining_sec>=3600).any();both+=int(has_variation and event and control)
  rows.append(dict(population=pop,definition=definition,patients=z.patient_id.nunique(),patients_multiple_episodes=count,patients_density_variation=variable,patients_variation_and_both_60min_outcomes=both))
pd.DataFrame(rows).to_csv(BASE/'results/within_patient_support.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
