"""Preserve the original annotation ledgers and count metadata availability."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import FROZEN

root=Path(__file__).resolve().parent
tables=root/"tables"
rh=pd.read_parquet(FROZEN/"stage1/rhythm_intervals.parquet")
runs=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet")
rec=pd.read_parquet(FROZEN/"stage1/beat_summary.parquet").set_index(["cohort","record"])
rows=[]
for key,g in rh.groupby(["cohort","record"]):
    g=g.sort_values("start_sample")
    m=rec.loc[key]
    boundaries=g[["start_sample","end_sample"]].to_numpy()
    assert (boundaries[:,1]>boundaries[:,0]).all()
    assert np.array_equal(boundaries[:-1,1],boundaries[1:,0])
    assert boundaries[0,0]==0 and boundaries[-1,1]<=m.raw_samples
    observed_samples=boundaries[-1,1]
    assert abs(observed_samples-m.record_dur_sec*m.fs)<=1
    assert np.allclose(g.start_sec, boundaries[:,0]/m.fs,rtol=0,atol=1e-6)
    assert np.allclose(g.end_sec, boundaries[:,1]/m.fs,rtol=0,atol=1e-6)
    rows.append(dict(cohort=key[0],record=key[1],patient=m.patient,
         raw_samples=m.raw_samples,analyzed_samples=observed_samples,intervals=len(g),
         known_samples=(g.end_sample-g.start_sample)[g.rhythm!="unknown"].sum(),
         source_af_samples=(g.end_sample-g.start_sample)[g.rhythm=="AF"].sum()))
pd.DataFrame(rows).to_csv(root/"quality_control/rhythm_reconciliation.csv",index=False)
rh.to_parquet(tables/"canonical_rhythm_intervals.parquet",index=False)
runs.to_parquet(tables/"af_episode_ledger.parquet",index=False)
meta=pd.read_csv("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv",dtype={"Data_ID":str})
meta=meta[meta.Data_ID.str.zfill(3).isin(rec.loc["SHDB"].index.str.zfill(3))]
assert not meta.Data_ID.duplicated().any()
names=["Age_at_Holter","Sex","AF_Type","Previous_AF_Ablation","Antiarrhythmic_Drug_BB",
       "Antiarrhythmic_Drug_nonBB","Echo_LVEF","Echo_LAD","PPM_on_Holter","PPM_after_Holter"]
rows=[dict(cohort="SHDB",field=name,matched_records=len(meta),populated=int(meta[name].notna().sum()))
      for name in names]
for cohort in ("IRIDIA","LTAFDB"):
    rows.extend(dict(cohort=cohort,field=name,matched_records=0,populated=0) for name in names)
pd.DataFrame(rows).to_csv(tables/"clinical_metadata_availability.csv",index=False)
