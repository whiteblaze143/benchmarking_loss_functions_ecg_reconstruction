"""Verify reconciliation, time cutoffs, and model denominators after the run."""
from pathlib import Path

import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
tables=root/"tables"
frozen=root.parent/"entrench_af/results/run_20261128T042010Z_cc84d8b0"
runs=pd.read_parquet(frozen/"stage2/runs_g0.parquet").set_index("run_id")
onset=pd.read_parquet(tables/"onset.parquet")
landmark=pd.read_parquet(tables/"landmark.parquet")
inventory=pd.read_csv(tables/"dataset_inventory.csv")
assert tuple(inventory[["recordings","runs","known_onset"]].sum())==(349,4425,4337)
assert (onset.groupby("hours").size()==4337).all()
assert not onset.duplicated(["hours","run"]).any()
for data in [onset,landmark]:
    d=data.merge(runs[["onset_sec","offset_sec","boundary_censored_start"]],
                  left_on="run",right_index=True,validate="many_to_one")
    assert not d.boundary_censored_start.any()
    index_time=d.onset_sec if "minutes" not in d else d.onset_sec+d.minutes*60
    assert np.all(d.end<=index_time+1e-6)
    if "minutes" in d:
        assert (d.offset_sec>index_time).all()
        assert np.allclose(d.end.where(d.exposure=="recent",index_time),index_time)
        assert np.allclose(d.end.where(d.exposure=="pre_onset",d.onset_sec),d.onset_sec)
    else:
        assert np.allclose(d.end,d.onset_sec)
    known=d[d.status=="defined"]
    assert (known.unknown_sec<1e-6).all()
    assert known.density.between(-1e-6,1+1e-6).all()
    assert known.burden.between(1e-9,1-1e-9).all()
    assert np.allclose(known.loc[known.runs==1,"density"],1)
models=pd.read_csv(tables/"termination_survival_models.csv")
for _,group in models.query("status=='fit'").groupby(["hours","sample"]):
    assert group.episodes.nunique()==group.events.nunique()==group.patients.nunique()==1
review=pd.read_csv(root/"clinical_review/case_key.csv")
assert len(review)==review.patient.nunique()==48
for c in ("onset_rhythm_sensitivity.csv","leave_one_cohort_out_ipcw.csv",
          "conditional_termination_and_recurrence_km.csv"):
    assert (tables/c).stat().st_size>100
print("Reconciliation, temporal eligibility, density, matched models, and review checks passed.")
