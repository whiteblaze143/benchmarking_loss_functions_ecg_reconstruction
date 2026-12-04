"""Repeat longer-history associations under alternate rhythm definitions."""
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

from ambulatory_long_lookback_ablation import FROZEN, features, metrics, tables


def source_runs(group):
    rows = list(group.sort_values("start_sec").itertuples())
    spans = []
    for i, row in enumerate(rows):
        if row.rhythm == "AF":
            if spans and spans[-1][1] == i - 1:
                spans[-1] = (spans[-1][0], i)
            else:
                spans.append((i, i))
    return [(rows[i].start_sec, rows[j].end_sec, i > 0 and rows[i-1].rhythm != "unknown",
             j+1 < len(rows) and rows[j+1].rhythm != "unknown") for i,j in spans]


def alternate_features(name, groups, unknown):
    out = []
    for key, runs in groups:
        if name == "source_annotations":
            spans = source_runs(runs)
        else:
            spans = [(r.onset_sec,r.offset_sec,not r.boundary_censored_start,
                      not r.boundary_censored_end and r.next_rhythm_class != "UNKNOWN")
                     for r in runs.sort_values("onset_sec").itertuples()]
        prior = []
        for start, end, onset_known, offset_known in spans:
            if onset_known:
                for h in (6,12,18,24):
                    if start >= h*3600:
                        row = metrics(prior,unknown.get(key,[]),start-h*3600,start)
                        if row["status"] == "defined":
                            out.append(dict(row,record=key[1],cohort=key[0],patient=runs.patient.iloc[0],
                                            hours=h,duration=end-start,terminated=offset_known))
            prior.append((start,end))
    return pd.DataFrame(out)


def fit_matched(data, name, entry):
    data = data[data.duration.gt(entry)].copy()
    key = ["cohort","record","end"]
    six = data[data.hours.eq(6)].set_index(key)
    rows = []
    for hours in (12,18,24):
        long = data[data.hours.eq(hours)].set_index(key)
        common = six.index.intersection(long.index)
        for width, group in [(6,six.loc[common]),(hours,long.loc[common])]:
            g=group.reset_index()
            patients=g.cohort+":"+g.patient.astype(str)
            info=dict(analysis=name,entry_seconds=entry,longer_hours=hours,exposure_hours=width,
                      episodes=len(g),patients=patients.nunique(),events=int(g.terminated.sum()))
            if min(info["patients"],info["events"]) < 50:
                rows.append(dict(info,status="insufficient support"))
                continue
            x=pd.DataFrame(dict(burden=10*g.burden,log_runs=np.log1p(g.runs),
                                log_recency=np.log1p(g.recency_sec),density=10*g.density))
            fit=PHReg(g.duration,x,status=g.terminated,strata=g.cohort,
                      entry=np.full(len(g),entry),ties="efron").fit(groups=patients)
            lo,hi=np.exp(fit.conf_int()[-1])
            rows.append(dict(info,status="fit",hr=np.exp(fit.params[-1]),lo=lo,hi=hi))
    return rows


if __name__ == "__main__":
    rhythm=pd.read_parquet(FROZEN/"stage1/rhythm_intervals.parquet")
    keys=["cohort","record"]
    unknown={key:list(g[["start_sec","end_sec"]].itertuples(index=False,name=None))
             for key,g in rhythm[rhythm.rhythm.eq("unknown")].groupby(keys)}
    bridged=pd.read_parquet(FROZEN/"stage2/runs_g0_continuity_nonsinus_gaps.parquet")
    rows=[]
    for name, groups in [("source_annotations",rhythm.groupby(keys)),
                         ("non_sinus_continuity",bridged.groupby(keys))]:
        rows.extend(fit_matched(alternate_features(name,groups,unknown),name,0))
    main=features().query("status=='defined'")
    ledger=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet").rename(columns={"run_id":"run"})
    linked=main.merge(ledger[keys+["run","terminates_to_confirmed_sinus"]],
                      on=keys+["run"],validate="many_to_one")
    for entry in (30,360):
        rows.extend(fit_matched(main,"harmonized_offsets",entry))
    sinus=linked[linked.cohort.ne("IRIDIA")].copy()
    sinus["terminated"] &= sinus.terminates_to_confirmed_sinus
    rows.extend(fit_matched(sinus,"documented_sinus",0))
    pd.DataFrame(rows).to_csv(tables/"long_lookback_rhythm_sensitivity.csv",index=False)
