"""Age and sex sensitivity for alternate rhythm definitions and delayed entry."""

import numpy as np
import pandas as pd

from ambulatory_demographic_sensitivity import association, attach, tables
from ambulatory_long_lookback_ablation import FROZEN, features
from ambulatory_long_lookback_rhythm import alternate_features

keys = ["cohort", "record"]
rhythm = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
bridged = pd.read_parquet(FROZEN / "stage2/runs_g0_continuity_nonsinus_gaps.parquet")
unknown = {key: list(group[["start_sec", "end_sec"]].itertuples(index=False, name=None))
           for key, group in rhythm[rhythm.rhythm.eq("unknown")].groupby(keys)}
main = features().query("status == 'defined'")
ledger = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet").rename(columns={"run_id": "run"})
sinus = main.merge(ledger[keys + ["run", "terminates_to_confirmed_sinus"]],
                   on=keys + ["run"], validate="many_to_one").query("cohort == 'SHDB'").copy()
sinus["terminated"] &= sinus.terminates_to_confirmed_sinus

analyses = [("harmonized_offsets", attach(main), (30, 360)),
            ("documented_sinus_cause_specific", attach(sinus), (0,))]
for label, source in [("source_annotations", rhythm), ("non_sinus_continuity", bridged)]:
    alternate = alternate_features(label, source[source.cohort.isin(["IRIDIA", "SHDB"])].groupby(keys), unknown)
    alternate["patient"] = alternate.cohort + ":" + alternate.patient
    analyses.append((label, attach(alternate), (0,)))

rows = []
for label, frame, landmarks in analyses:
    frame = frame.assign(log_runs=np.log1p(frame.runs), log_recency=np.log1p(frame.recency_sec))
    for landmark in landmarks:
        data = frame[frame.duration.gt(landmark)]
        key = keys + ["end"]
        if "run" in frame:
            key = keys + ["run"]
        six = data[data.hours.eq(6)].set_index(key)
        samples = [(6, 6, six)]
        for hours in (12, 18, 24):
            longer = data[data.hours.eq(hours)].set_index(key)
            shared = six.index.intersection(longer.index)
            samples.extend([(hours, 6, six.loc[shared]), (hours, hours, longer.loc[shared])])
        for matched_hours, width, group in samples:
            group = group.reset_index()
            info = dict(analysis=label, matched_hours=matched_hours, window=width, landmark_sec=landmark,
                        episodes=len(group), patients=group.patient.nunique(), events=group.terminated.sum())
            if min(info["patients"], info["events"]) < 30:
                rows.append(dict(info, status="insufficient support"))
            else:
                rows.extend(dict(info, **{key: value for key, value in result.items() if key not in info},
                                 status="estimated")
                            for result in association(group, width, landmark, modifiers=("none",)))

pd.DataFrame(rows).to_csv(tables / "ambulatory_demographics_rhythm_cox.csv", index=False)
