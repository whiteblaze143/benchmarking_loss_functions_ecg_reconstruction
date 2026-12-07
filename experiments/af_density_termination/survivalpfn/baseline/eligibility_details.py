"""Write eligibility stages and saturation with explicit denominators."""
from pathlib import Path

import numpy as np
import pandas as pd

tables=Path(__file__).resolve().parent/"tables"
onset=pd.read_parquet(tables/"onset.parquet")
windows=pd.read_parquet(tables/"window.parquet")
rows=[]
for label,frame in [("Pooled",onset),*onset.groupby("cohort")]:
    for hours,g in frame.groupby("hours"):
        observed=g.status!="insufficient_history"
        known=observed & (g.unknown_sec<=1e-6)
        defined=g.status=="defined"
        a=g[defined]
        by_patient=a.groupby("patient").density.agg(["size","min","max"])
        rows.append(dict(cohort=label,hours=hours,known_onset=len(g),
           sufficient_record_length=int(observed.sum()),known_rhythm=int(known.sum()),
           prior_af=int((known & (g.af_sec>0)).sum()),
           burden_between_0_and_1=int((known & g.burden.between(0,1,inclusive="neither")).sum()),
           defined=int(defined.sum()),multirun=int((a.runs>=2).sum()),below_099=int((a.density<.99).sum()),
           terminations=int(a.terminated.sum()),censored=int((~a.terminated).sum()),
           patients=len(by_patient),repeated_patients=int((by_patient["size"]>=2).sum()),
           patient_range_ge_01=int(((by_patient["max"]-by_patient["min"])>=.1).sum())))
pd.DataFrame(rows).to_csv(tables/"onset_aligned_eligibility_full.csv",index=False)

rows=[]
for (cohort,hours),frame in windows.groupby(["cohort","hours"]):
    for architecture,group in [("all",frame),("single",frame[frame.runs==1]),
                               ("multiple",frame[frame.runs>=2])]:
        available=group[group.status=="defined"].copy()
        if not group.empty:
            available["near_one"]=available.density>=.99
            rows.append(dict(cohort=cohort,hours=hours,architecture=architecture,
               windows=len(group),patients=group.patient.nunique(),defined=len(available),
               defined_patients=available.patient.nunique(),near_one=int(available.near_one.sum()),
               one_to_numerical_tolerance=int(np.isclose(available.density,1,rtol=0,atol=1e-10).sum()),
               median=available.density.median(),q25=available.density.quantile(.25),
               q75=available.density.quantile(.75),
               mean_patient_near_one_rate=available.groupby("patient").near_one.mean().mean()))
pd.DataFrame(rows).to_csv(tables/"density_saturation_audit.csv",index=False)

defined=windows[(windows.hours==6)&(windows.status=="defined")].copy()
defined["near_one"]=defined.density>=.99
rows=[]
for label,g in [("Pooled",defined),*defined.groupby("cohort")]:
    for near_one,x in g.groupby("near_one"):
        patients=x.groupby("patient")[["af_sec","offsets"]].sum()
        af_hours=x.af_sec.sum()/3600
        rows.append(dict(cohort=label,near_one=near_one,n_windows=len(x),
              n_patients=len(patients),af_hours=af_hours,offsets=int(x.offsets.sum()),
              pooled_offsets_per_af_hour=x.offsets.sum()/af_hours,
              mean_patient_offsets_per_af_hour=(patients.offsets/(patients.af_sec/3600)).mean()))
pd.DataFrame(rows).to_csv(tables/"patient_weighted_six_hour_rates.csv",index=False)
