"""Run descriptive and temporal eligibility analyses on the frozen Holter ledgers."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT.parent / "entrench_af/results/run_20261128T042010Z_cc84d8b0"
sys.path.insert(0, str(ROOT.parent / "af_density_v4/metrics"))
from af_pattern_metrics import charitos_density
from density_fast import exact_density

KEY = ["cohort", "record"]
HOUR = 3600
TOL = 1e-6


def metrics(runs, unknown, start, end):
    duration = end - start
    clips = [(max(start, x), min(end, y)) for x, y in runs
             if x < end and y > start]
    times = np.asarray([b - a for a, b in clips])
    af = times.sum()
    missing = sum(max(0, min(end, b) - max(start, a)) for a, b in unknown)
    if missing > TOL:
        status, density = "insufficient_known_rhythm", np.nan
    elif af <= TOL:
        status, density = "zero_af_burden", np.nan
    elif duration - af <= TOL:
        status, density = "continuous_af", np.nan
    else:
        status = "defined"
        density = exact_density(clips, duration)
        assert -TOL <= density <= 1 + TOL
    gaps = [b[0] - a[1] for a, b in zip(clips, clips[1:])]
    return dict(start=start, end=end, af_sec=af, unknown_sec=missing,
                burden=af/duration, burden_upper=(af+missing)/duration,
                density=density, status=status, runs=len(clips),
                longest_sec=times.max() if len(times) else 0,
                longest_share=times.max()/af if af else np.nan,
                median_sec=np.median(times) if len(times) else np.nan,
                gap_median_sec=np.median(gaps) if gaps else np.nan,
                recency_sec=end-clips[-1][1] if clips else np.nan)


def main():
    files = ["stage1/beat_summary.parquet", "stage1/rhythm_intervals.parquet",
             "stage2/runs_g0.parquet"]
    recordings, rhythms, episodes = [pd.read_parquet(FROZEN / f) for f in files]
    assert not recordings.duplicated(KEY).any()
    recordings.to_csv(ROOT/"tables/patient_recording_manifest.csv",index=False)
    inventory = recordings.groupby("cohort").agg(
        recordings=("record","size"), recorded_patients=("patient","nunique"))
    inventory = inventory.join(episodes.groupby("cohort").agg(
        af_patients=("patient","nunique"), runs=("run_id","size")))
    known = episodes[~episodes.boundary_censored_start]
    inventory["known_onset"] = known.groupby("cohort").run_id.size()
    inventory["completed_known_onset"] = known[~known.boundary_censored_end].groupby("cohort").run_id.size()
    inventory["right_censored_known_onset"] = inventory.known_onset - inventory.completed_known_onset
    inventory.to_csv(ROOT/"tables/dataset_inventory.csv")
    datasets = {"window": [], "onset": [], "landmark": [], "recurrence": [], "qc": []}
    for key, blocks in rhythms.groupby(KEY):
        m, = recordings[(recordings.cohort == key[0]) &
                        (recordings.record == key[1])].itertuples()
        base = dict(cohort=key[0], record=key[1], patient=f"{key[0]}:{m.patient}")
        obs = m.record_dur_sec
        blocks = blocks.sort_values("start_sec")
        assert np.allclose(blocks.start_sec.iloc[1:], blocks.end_sec.iloc[:-1], rtol=0, atol=TOL)
        assert abs(blocks.start_sec.iloc[0]) < TOL and abs(blocks.end_sec.iloc[-1]-obs) < TOL
        unknown = list(blocks.loc[blocks.rhythm == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None))
        rr = episodes[(episodes.cohort == key[0]) & (episodes.record == key[1])].sort_values("onset_sec")
        rows = list(rr.itertuples())
        runs = [(r.onset_sec, r.offset_sec) for r in rows]
        assert all(b <= c+TOL for (_, b), (c, _) in zip(runs, runs[1:]))
        datasets["qc"].append(dict(base, duration=obs, intervals=len(blocks), runs=len(rows)))
        for hours in [0, 1, 3, 6, 12, 24, 48]:
            width = hours*HOUR if hours else obs
            for j in range(int((obs+TOL)//width) if hours in (0,3,6,12) else int(obs+TOL >= width)):
                start, end = j*width, min(obs,(j+1)*width)
                data = metrics(runs, unknown, start, end)
                offsets = [r for r in rows if start <= r.offset_sec < end and not r.boundary_censored_end
                           and r.next_rhythm_class != "UNKNOWN"]
                datasets["window"].append(dict(base, **data, hours=hours,
                     offsets=len(offsets), sinus_offsets=sum(r.terminates_to_confirmed_sinus for r in offsets)))
        for i, r in enumerate(rows):
            onset, offset = r.onset_sec, r.offset_sec
            flag = not r.boundary_censored_end and r.next_rhythm_class != "UNKNOWN"
            event = dict(run=r.run_id, duration=r.dur_sec, terminated=flag,
                         sinus=r.terminates_to_confirmed_sinus, next_rhythm=r.next_rhythm_class)
            if not r.boundary_censored_start:
                prior = runs[:i]
                assert all(b <= onset+TOL for _, b in prior)
                for hours in (1,3,6,12):
                    start = onset-hours*HOUR
                    data = (metrics(prior, unknown, start, onset) if start >= 0
                            else dict(start=start,end=onset,status="insufficient_history"))
                    datasets["onset"].append(dict(base, **event, **data, hours=hours))
                for minutes in (6,30,60,120):
                    t = onset + minutes*60
                    if t >= offset:
                        continue
                    for label, anchor in [("recent", t), ("pre_onset", onset)]:
                        if anchor < 6*HOUR:
                            continue
                        data = metrics(runs[:i+1] if label=="recent" else prior,
                                       unknown, anchor-6*HOUR, anchor)
                        assert data["end"] <= t
                        datasets["landmark"].append(dict(base, **event, **data,
                            minutes=minutes, exposure=label, remaining=offset-t))
            if not r.boundary_censored_end and offset >= 6*HOUR:
                next_onset = rows[i+1].onset_sec if i+1 < len(rows) else obs
                gap = next_onset-offset
                first_unknown = min((a-offset for a,b in unknown if a >= offset-TOL), default=np.inf)
                data = metrics(runs[:i+1], unknown, offset-6*HOUR, offset)
                datasets["recurrence"].append(dict(base, **event, **data,
                    followup=min(gap,first_unknown), recurred=i+1 < len(rows) and gap < first_unknown))
    for tag, data in datasets.items():
        pd.DataFrame(data).to_parquet(ROOT / "tables" / f"{tag}.parquet", index=False)
    windows = pd.DataFrame(datasets["window"])
    groups = windows.groupby(["cohort","hours"])
    summary = groups.agg(windows=("status","size"), patients=("patient","nunique"),
                         defined=("density","count"), median=("density","median"))
    summary["saturated"] = groups.density.apply(lambda x: (x>=.99).sum())
    summary.to_csv(ROOT/"tables/density_distribution_by_cohort.csv")
    onset = pd.DataFrame(datasets["onset"])
    defined = onset[onset.status=="defined"]
    summary = defined.groupby(["hours","cohort"]).agg(
        episodes=("run","size"), patients=("patient","nunique"),
        terminations=("terminated","sum"), median=("density","median"))
    summary["below_099"] = defined.groupby(["hours","cohort"]).density.apply(lambda x:(x<.99).sum())
    summary.to_csv(ROOT/"tables/onset_aligned_eligibility.csv")
    windows["density_group"] = pd.cut(windows.density,[0,.5,.8,.99,1+TOL],include_lowest=True)
    summary = windows.groupby(["cohort","hours","density_group"], observed=True).agg(
        patients=("patient","nunique"), windows=("status","size"),
        af_sec=("af_sec","sum"), offsets=("offsets","sum"), sinus=("sinus_offsets","sum"))
    summary["offsets_per_af_hour"] = summary.offsets*HOUR/summary.af_sec
    summary.to_csv(ROOT/"tables/density_termination_descriptive.csv")
    (ROOT/"quality_control/input_hashes.json").write_text(json.dumps({
        f:hashlib.sha256((FROZEN/f).read_bytes()).hexdigest() for f in files}, indent=2))


if __name__ == "__main__":
    assert np.isclose(metrics([(10,20)],[],0,100)["density"], 1)
    assert np.isclose(metrics([(40,50)],[],0,100)["density"], 1)
    assert np.isclose(metrics([(20,40)],[],0,200)["density"], 1)
    assert metrics([(5,20)],[(0,1)],0,100)["status"] == "insufficient_known_rhythm"
    assert metrics([(10,20),(40,55)],[],0,40)["af_sec"] == 10
    assert np.isnan(metrics([],[],0,100)["density"])
    assert np.isnan(metrics([(0,100)],[],0,100)["density"])
    assert metrics([(10,20),(21,31)],[],0,100)["density"] > metrics([(10,20),(80,90)],[],0,100)["density"]
    main()
