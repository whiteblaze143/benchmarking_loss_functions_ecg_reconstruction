"""Recompute landmark and recurrence comparisons under two annotation tiers."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

from run_all import FROZEN, HOUR, metrics

tables = Path(__file__).resolve().parent / "tables"
rhythm = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
by_record = dict(tuple(rhythm.groupby(["cohort","record"])))
samples = []
for tier, file in [
    ("source", None),
    ("non_sinus_continuity","runs_g0_continuity_nonsinus_gaps.parquet"),
]:
    if file:
        runs = pd.read_parquet(FROZEN/"stage2"/file)
    else:
        rows = []
        for _, frame in by_record.items():
            ann = list(frame.sort_values("start_sec").itertuples())
            for i, row in enumerate(ann):
                if row.rhythm != "AF" or (i and ann[i-1].rhythm=="AF"):
                    continue
                j = i+1
                while j<len(ann) and ann[j].rhythm=="AF":
                    j += 1
                next_class = ann[j].rhythm_class if j<len(ann) else "BOUNDARY_END"
                rows.append(dict(cohort=row.cohort,record=row.record,patient=row.patient,
                    onset_sec=row.start_sec,offset_sec=ann[j-1].end_sec,
                    boundary_censored_start=i==0 or ann[i-1].rhythm=="unknown",
                    boundary_censored_end=j==len(ann),next_rhythm_class=next_class))
        runs = pd.DataFrame(rows)
    for key, frame in runs.groupby(["cohort","record"]):
        ann = by_record[key]
        end_record = ann.end_sec.max()
        unknown = list(ann.loc[ann.rhythm=="unknown",["start_sec","end_sec"]].itertuples(index=False,name=None))
        episodes = list(frame.sort_values("onset_sec").itertuples())
        for i,e in enumerate(episodes):
            onset, offset = e.onset_sec,e.offset_sec
            observed = not e.boundary_censored_end and e.next_rhythm_class!="UNKNOWN"
            base = dict(tier=tier,cohort=e.cohort,patient=f"{e.cohort}:{e.patient}",duration=offset-onset,
                        sinus=e.next_rhythm_class in ("CONFIRMED_SINUS_N","SINUS_BRADYCARDIA"))
            t = onset+1800
            if not e.boundary_censored_start and t<offset:
                event = observed and offset-t<=3600
                if event or offset-t>3600:
                    for label,anchor,last in [("recent",t,i+1),("pre_onset",onset,i)]:
                        if anchor>=6*HOUR:
                            prior=[(r.onset_sec,r.offset_sec) for r in episodes[:last]]
                            data=metrics(prior,unknown,anchor-6*HOUR,anchor)
                            samples.append(dict(base,**data,analysis=label,event=event))
            if observed and offset>=6*HOUR:
                next_onset=episodes[i+1].onset_sec if i+1<len(episodes) else end_record
                first_unknown=min((a for a,b in unknown if a>=offset-1e-6),default=np.inf)
                event=i+1<len(episodes) and next_onset<first_unknown and next_onset-offset<=360
                if event or min(next_onset,first_unknown)-offset>=360:
                    prior=[(r.onset_sec,r.offset_sec) for r in episodes[:i+1]]
                    data=metrics(prior,unknown,offset-6*HOUR,offset)
                    samples.append(dict(base,**data,analysis="recurrence",event=event))
sample=pd.DataFrame(samples)
sample.to_parquet(tables/"alternate_rhythm_fixed_horizon_features.parquet",index=False)
rows=[]
for (tier,label), group in sample.groupby(["tier","analysis"]):
    eligible=group[group.status=="defined"].copy()
    samples_to_fit=[(label,eligible)]
    if label=="recurrence":
        samples_to_fit.append(("recurrence_documented_sinus",eligible[eligible.sinus]))
    for name,d in samples_to_fit:
        d=d.assign(event=d.event.astype(int),density_01=10*d.density,log_runs=np.log1p(d.runs),
                   log_recency=np.log1p(d.recency_sec),log_duration=np.log(d.duration))
        info=dict(tier=tier,analysis=name,episodes=len(d),patients=d.patient.nunique(),events=int(d.event.sum()))
        if d.patient.nunique()<50 or min(d.event.sum(),len(d)-d.event.sum())<30:
            rows.append(dict(info,status="limited support"))
            continue
        adjust=" + log_duration" if label=="recurrence" else " + log_recency" if label=="pre_onset" else ""
        fit=smf.glm("event ~ density_01 + burden + log_runs + C(cohort)"+adjust,d,family=Binomial()).fit(
            cov_type="cluster",cov_kwds={"groups":d.patient})
        lo,hi=fit.conf_int().loc["density_01"]
        rows.append(dict(info,status="fit",odds_ratio=np.exp(fit.params.density_01),ci_lo=np.exp(lo),ci_hi=np.exp(hi)))
pd.DataFrame(rows).to_csv(tables/"alternate_rhythm_fixed_horizon_models.csv",index=False)
