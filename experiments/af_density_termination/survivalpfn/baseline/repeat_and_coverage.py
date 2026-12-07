"""Audit repeat recordings and explicitly labeled partial-coverage densities."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import FROZEN, metrics

tables=Path(__file__).resolve().parent/"tables"
w=pd.read_parquet(tables/"window.parquet")
full=w[w.hours==0].copy()
full["recordings_in_registry"]=full.groupby("patient").record.transform("size")
full[full.recordings_in_registry>1].to_csv(tables/"repeated_recording_density.csv",index=False)
r=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet")
runs={key:list(x[["onset_sec","offset_sec"]].itertuples(index=False,name=None))
      for key,x in r.groupby(["cohort","record"])}
rows=[]
for a in w[w.hours.isin([0,24,48])].itertuples():
    coverage=1-a.unknown_sec/(a.end-a.start)
    for limit in (.95,.99,1):
        if coverage+1e-10<limit:
            continue
        # This assignment fixes missing rhythm to non-AF on the physical clock.
        d=metrics(runs.get((a.cohort,a.record),[]),[],a.start,a.end)
        rows.append(dict(cohort=a.cohort,patient=a.patient,record=a.record,hours=a.hours,
             coverage=coverage,coverage_floor=limit,unknown_sec=a.unknown_sec,
             density_if_unknown_nonaf=d["density"],primary_status=a.status))
pd.DataFrame(rows).to_csv(tables/"long_window_coverage_sensitivity.csv",index=False)

# Compare separate sessions on equal physical observation support. Start one
# hour into the record to avoid using the startup calibration interval.
rhythm=pd.read_parquet(FROZEN/"stage1/rhythm_intervals.parquet")
unknown={key:list(g[["start_sec","end_sec"]].itertuples(index=False,name=None))
         for key,g in rhythm[rhythm.rhythm=="unknown"].groupby(["cohort","record"])}
repeat=[]
for a in full[full.recordings_in_registry>1].itertuples():
    key=(a.cohort,a.record)
    for start in (3600,25200):
        end=start+21600
        if a.end<end:
            repeat.append(dict(cohort=a.cohort,record=a.record,patient=a.patient,
                              start=start,status="insufficient_recording_time"))
            continue
        x=metrics(runs.get(key,[]),unknown.get(key,[]),start,end)
        repeat.append(dict(cohort=a.cohort,record=a.record,patient=a.patient,**x))
repeat=pd.DataFrame(repeat)
repeat.to_csv(tables/"repeat_sessions_equal_windows.csv",index=False)
summary=[]
for (cohort,start),g in repeat.groupby(["cohort","start"]):
    defined=g[g.status=="defined"]
    both=defined.groupby("patient").filter(lambda patient: len(patient)>=2)
    patients=both.groupby("patient").agg(
        density_min=("density","min"),density_max=("density","max"),
        burden_min=("burden","min"),burden_max=("burden","max"),
        longest_share_min=("longest_share","min"),longest_share_max=("longest_share","max"))
    summary.append(dict(cohort=cohort,start_sec=start,repeat_patients=g.patient.nunique(),
        sessions=len(g),defined_sessions=len(defined),patients_with_two_defined=len(patients),
        median_density_range=(patients.density_max-patients.density_min).median(),
        median_burden_range=(patients.burden_max-patients.burden_min).median(),
        median_longest_share_range=(patients.longest_share_max-patients.longest_share_min).median()))
pd.DataFrame(summary).to_csv(tables/"repeat_session_eligibility.csv",index=False)
