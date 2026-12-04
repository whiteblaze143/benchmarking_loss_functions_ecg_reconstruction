"""Matched six-hour versus longer pre-onset AF history analyses."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

from ambulatory_history_ablation import KEY, compare, tables
from ambulatory_prior_episode_ablation import RUN, RECORD
from run_all import FROZEN, TOL, metrics

HOURS = (6, 12, 18, 24)
BASE = ["burden", "log_runs", "log_recency"]


def features():
    onset = pd.read_parquet(tables / "onset.parquet").query("hours == 6")
    runs = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet").rename(columns={"run_id": "run"})
    runs["completed"] = (~runs.boundary_censored_start & ~runs.boundary_censored_end
                         & runs.next_rhythm_class.ne("UNKNOWN"))
    rhythm = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet").query("rhythm == 'unknown'")
    unknown = {k: list(g[["start_sec", "end_sec"]].itertuples(index=False, name=None))
               for k, g in rhythm.groupby(RECORD)}
    out = []
    for key, record in runs.groupby(RECORD):
        index = onset[onset.cohort.eq(key[0]) & onset.record.eq(key[1])].set_index("run")
        record = record.sort_values("onset_sec")
        intervals = list(record[["onset_sec", "offset_sec"]].itertuples(index=False, name=None))
        for i, run in enumerate(record.itertuples()):
            if run.run not in index.index:
                continue
            seed = index.loc[run.run]
            end = run.onset_sec
            assert abs(seed.end - end) <= TOL
            assert abs(seed.duration - run.dur_sec) <= TOL
            for h in HOURS:
                start = end-h*3600
                row = (metrics(intervals[:i], unknown.get(key, []), start, end)
                       if start >= 0 else {"status": "insufficient_history"})
                if row["status"] == "defined":
                    prev = record.iloc[:i]
                    prev = prev[prev.completed & prev.onset_sec.ge(start) & prev.offset_sec.le(end-TOL)]
                    row.update(log_runs=np.log1p(row["runs"]), log_recency=np.log1p(row["recency_sec"]),
                               available=int(len(prev)>0),
                               last=np.log1p(prev.dur_sec.iloc[-1]) if len(prev) else 0.,
                               log_median=np.log1p(row["median_sec"]))
                    if h == 6:
                        assert np.isclose(row["density"], seed.density)
                if h == 6:
                    assert row["status"] == seed.status
                out.append(dict(cohort=key[0], record=key[1], patient=seed.patient, run=run.run,
                                hours=h, duration=seed.duration, terminated=seed.terminated, **row))
    x = pd.DataFrame(out)
    assert not x.duplicated(KEY+["hours"]).any() and len(x)==len(onset)*len(HOURS)
    old = pd.read_parquet(tables / "onset.parquet").query("hours == 12").set_index(KEY)
    new = x[x.hours.eq(12)].set_index(KEY).loc[old.index]
    assert new.status.eq(old.status).all()
    assert np.allclose(new.density, old.density, equal_nan=True)
    return x


def support(frame, study, horizon=3600):
    rows = []
    for cohort, group in frame.groupby("cohort"):
        e = group.terminated & group.duration.le(horizon)
        c = group.duration.gt(horizon)
        rows.append(dict(study=study, cohort=cohort, episodes=len(group), patients=group.patient.nunique(),
                         ended=int(e.sum()), ongoing=int(c.sum()), censored=int((~(e|c)).sum()),
                         end_patients=group.patient[e].nunique(), ongoing_patients=group.patient[c].nunique()))
    return rows


def cox(frame, history, study):
    out = []
    for suffix in ("6h", f"{history}h"):
        for landmark in (0, 1800):
            g = frame[frame.duration.gt(landmark)].copy()
            for label, columns in [("density_only", ["density"]), ("adjusted", [*BASE, "density"]),
                                   ("last_duration", [*BASE,"available","last"])]:
                terms = [f"{c}_{suffix}" for c in columns]
                x = g[terms].copy()
                x.loc[:, [c for c in x if c.startswith(("density_","burden_"))]] *= 10
                selected = next((t for t in terms if t.startswith(("density_","last_"))), None)
                row = dict(study=study, exposure=suffix, landmark_sec=landmark, model=label,
                           term=selected, episodes=len(g), patients=g.patient.nunique(), events=int(g.terminated.sum()))
                if len(g)<50 or g.patient.nunique()<30 or np.linalg.matrix_rank(x.to_numpy())<len(terms):
                    out.append(dict(row,status="insufficient support"))
                    continue
                from warnings import catch_warnings, simplefilter
                from statsmodels.tools.sm_exceptions import ConvergenceWarning
                try:
                    with catch_warnings():
                        simplefilter("error", ConvergenceWarning)
                        fit = PHReg(g.duration, x, status=g.terminated, strata=g.cohort,
                                    entry=np.full(len(g),landmark), ties="efron").fit(groups=g.patient)
                except (np.linalg.LinAlgError, ConvergenceWarning):
                    out.append(dict(row,status="fit failed"))
                    continue
                i=terms.index(selected)
                lo, hi = np.exp(fit.conf_int()[i])
                out.append(dict(row,status="fit",hr=np.exp(fit.params[i]),lo=lo,hi=hi))
    return out


def matched_frame(x, h):
    eligible = x.query("status == 'defined'").set_index(KEY+["hours"])
    six, long = eligible.xs(6,level="hours"), eligible.xs(h,level="hours")
    columns = BASE + ["density","available","last","longest_share","log_median"]
    common = six[["duration","terminated"]].join(six[columns].add_suffix("_6h")).join(
        long[columns].add_suffix(f"_{h}h"),how="inner").reset_index()
    return common


def analyze(job):
    x, h = job
    common = matched_frame(x, h)
    study=f"matched_6h_{h}h"
    coverage=support(common, study)
    assoc=cox(common,h,study) if len(common)>=50 else []
    results, extra, gates = [], [], []
    landmark = common[common.duration.gt(1800)].assign(duration=lambda s:s.duration-1800)
    for task, original in [(study,common),(study+"_at_30min",landmark)]:
        for last_only in (False, True):
            label = task + "_completed_prior" if last_only else task
            frame = (original[original.available_6h.eq(1) & original[f"available_{h}h"].eq(1)]
                     if last_only else original)
            checks = support(frame, label)
            if label != study:
                coverage.extend(checks)
            ok = [c["cohort"] for c in checks if min(c["ended"],c["ongoing"])>=10
                  and min(c["end_patients"],c["ongoing_patients"])>=5]
            if len(ok)<2:
                gates.append(dict(study=label,status="insufficient outcome support",cohorts=",".join(ok)))
                continue
            models = ({"history":BASE,"last":BASE+["last"],"last_density":BASE+["last","density"]}
                      if last_only else {"history":BASE,"density":BASE+["density"]})
            pairs = [("history","last"),("last","last_density")] if last_only else [("history","density")]
            if not last_only and task == study:
                models.update(lengths=BASE+["longest_share","log_median"],
                              lengths_density=BASE+["longest_share","log_median","density"])
                pairs.extend([("history","lengths"),("lengths","lengths_density")])
            specs={}
            contrasts=[]
            for hours in (6,h):
                suffix=f"_{hours}h"
                specs.update({name+suffix:[c+suffix for c in terms] for name,terms in models.items()})
                contrasts.extend((a+suffix,b+suffix) for a,b in pairs)
            inter = ("last",) if last_only else ("history","density")
            contrasts.extend((f"{name}_6h",f"{name}_{h}h") for name in inter)
            results.extend(compare(frame,label,specs,contrasts,calibration=True,extended_rows=extra,
                                   held_out=ok))
            gates.append(dict(study=label,status="evaluated",cohorts=",".join(ok)))
    return results,extra,coverage,assoc,gates


if __name__=="__main__":
    x=features()
    cov=x.groupby(["hours","cohort","status"]).agg(episodes=("run","size"),patients=("patient","nunique"))
    cov.to_csv(tables/"long_lookback_eligibility.csv")
    print(cov.to_string(),flush=True)
    density_rows = []
    for h in HOURS[1:]:
        matched = matched_frame(x,h)
        for cohort, group in [("Pooled",matched), *matched.groupby("cohort")]:
            six, longer = group.density_6h, group[f"density_{h}h"]
            density_rows.append(dict(long_hours=h, cohort=cohort, episodes=len(group),
                                     patients=group.patient.nunique(),
                                     med_abs_change=(six-longer).abs().median(),
                                     spearman=six.corr(longer,method="spearman") if len(group)>1 else np.nan,
                                     near_one_6h=six.ge(.99).mean(), near_one_long=longer.ge(.99).mean()))
    pd.DataFrame(density_rows).to_csv(tables/"long_lookback_density_change.csv",index=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups=list(pool.map(analyze,[(x,h) for h in HOURS[1:]]))
    for name,rows in zip(("prediction","metrics","support","cox","gates"),zip(*groups)):
        pd.DataFrame([row for group in rows for row in group]).to_csv(tables/f"long_lookback_{name}.csv",index=False)
