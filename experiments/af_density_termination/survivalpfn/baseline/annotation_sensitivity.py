"""Compare AF annotations on the same physical windows."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import FROZEN, metrics

root=Path(__file__).resolve().parent
w=pd.read_parquet(root/"tables/window.parquet").query("hours == 6")
rh=pd.read_parquet(FROZEN/"stage1/rhythm_intervals.parquet")
alt=pd.read_parquet(FROZEN/"stage2/runs_g0_continuity_nonsinus_gaps.parquet")
primary=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet")
rng=np.random.default_rng(271)
compare=[]
uncertainty=[]
for (cohort, record), group in w.groupby(["cohort","record"]):
    x=rh[(rh.cohort==cohort)&(rh.record==record)]
    y=alt[(alt.cohort==cohort)&(alt.record==record)]
    z=primary[(primary.cohort==cohort)&(primary.record==record)]
    source=list(x.loc[x.rhythm=="AF",["start_sec","end_sec"]].itertuples(index=False,name=None))
    unknown=list(x.loc[x.rhythm=="unknown",["start_sec","end_sec"]].itertuples(index=False,name=None))
    bridged=list(y[["onset_sec","offset_sec"]].itertuples(index=False,name=None))
    native=list(z[["onset_sec","offset_sec"]].itertuples(index=False,name=None))
    for row in group.itertuples():
        if row.status=="defined":
            for label,runs in [("source",source),("non_sinus_continuity",bridged)]:
                d=metrics(runs,unknown,row.start,row.end)
                compare.append(dict(cohort=cohort,record=record,patient=row.patient,start=row.start,
                      tier=label,primary_density=row.density,alternative_density=d["density"],
                      alternative_status=d["status"],primary_burden=row.burden,
                      alternative_burden=d["burden"]))
        if row.status!="insufficient_known_rhythm":
            continue
        holes=[(max(a,row.start),min(b,row.end)) for a,b in unknown if a<row.end and b>row.start]
        if not holes:
            continue
        fixed=[(max(a,row.start),min(b,row.end)) for a,b in native if a<row.end and b>row.start]
        exact=len(holes)<=5
        masks=(product([False,True], repeat=len(holes)) if exact else
               np.vstack([np.zeros(len(holes),bool),np.ones(len(holes),bool),
                          rng.integers(0,2,size=(32,len(holes))).astype(bool)]))
        densities=[]
        undefined=0
        for mask in masks:
            merged=[]
            for a,b in sorted(fixed + [gap for gap,m in zip(holes,mask) if m]):
                if merged and a<=merged[-1][1]+1e-7:
                    merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                else:
                    merged.append((a,b))
            value=metrics(merged,[],row.start,row.end)["density"]
            if np.isfinite(value):
                densities.append(value)
            else:
                undefined+=1
        uncertainty.append(dict(cohort=cohort,record=record,patient=row.patient,start=row.start,
               ambiguous_intervals=len(holes),whole_interval_assignments_exhaustive=exact,
               defined=len(densities),undefined=undefined,minimum=min(densities,default=np.nan),
               maximum=max(densities,default=np.nan)))
pd.DataFrame(compare).to_csv(root/"tables/density_annotation_sensitivity.csv",index=False)
pd.DataFrame(uncertainty).to_csv(root/"tables/density_uncertainty_bounds.csv",index=False)
