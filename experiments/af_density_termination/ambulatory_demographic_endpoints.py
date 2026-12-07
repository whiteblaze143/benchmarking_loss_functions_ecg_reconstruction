"""Complete-case age and sex sensitivity for exploratory ambulatory endpoints."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from ambulatory_demographic_sensitivity import attach, groups, tables

landmark = attach(pd.read_parquet(tables / "landmark.parquet").query("minutes == 30 and status == 'defined'"))
recurrence = attach(pd.read_parquet(tables / "recurrence.parquet").query("status == 'defined'"))
windows = attach(pd.read_parquet(tables / "window.parquet").query("hours == 6 and status == 'defined'"))

analyses = []
for exposure, frame in landmark.groupby("exposure"):
    event = frame.terminated & frame.remaining.le(3600)
    evaluable = event | frame.remaining.gt(3600)
    recency = " + log_recency" if exposure == "pre_onset" else ""
    analyses.append((f"next_hour_{exposure}", frame.loc[evaluable].assign(event=event),
                     " + log_runs" + recency, None))
for label, frame in [("all", recurrence), ("sinus", recurrence[recurrence.sinus])]:
    event = frame.recurred & frame.followup.le(360)
    evaluable = event | frame.followup.ge(360)
    analyses.append((f"recurrence_6min_{label}", frame.loc[evaluable].assign(event=event),
                     " + log_runs + log_duration", None))
analyses.extend([
    ("same_window_offsets", windows.assign(event=windows.offsets), "", "af_sec"),
    ("same_window_sinus_offsets", windows.query("cohort == 'SHDB'").assign(event=windows.sinus_offsets),
     "", "af_sec"),
])

rows = []
for name, frame, history, offset in analyses:
    frame = frame.assign(event=frame.event.astype(int), density10=10 * frame.density,
                         burden10=10 * frame.burden)
    if "log_runs" in history:
        frame["log_runs"] = np.log1p(frame.runs)
    if "log_recency" in history:
        frame["log_recency"] = np.log1p(frame.recency_sec)
    if "log_duration" in history:
        frame["log_duration"] = np.log(frame.duration)
    for label, mask in groups(frame).items():
        subset = frame.loc[mask]
        info = dict(analysis=name, subgroup=label, records=len(subset),
                    patients=subset.patient.nunique(), events=subset.event.sum())
        family = sm.families.Poisson() if offset else sm.families.Binomial()
        supported = info["patients"] >= 30 and info["events"] >= 50 if offset else (
            min((subset.event == outcome).sum() for outcome in (0, 1)) >= 10
            and min(subset.loc[subset.event.eq(outcome), "patient"].nunique() for outcome in (0, 1)) >= 5)
        if not supported:
            rows.append(dict(info, status="insufficient support"))
            continue
        formula = "event ~ density10 + burden10 + C(cohort)" + history
        for adjusted in (False, True):
            covariates = [col for col in ("age10", "female") if subset[col].nunique() > 1]
            spec = formula + (" + " + " + ".join(covariates) if adjusted and covariates else "")
            fit = smf.glm(spec, subset, family=family,
                          offset=np.log(subset[offset] / 3600) if offset else None)
            if np.linalg.matrix_rank(fit.exog) < fit.exog.shape[1]:
                rows.append(dict(info, adjusted=adjusted, status="rank deficient"))
                continue
            result = fit.fit(cov_type="cluster", cov_kwds={"groups": subset.patient})
            lo, hi = result.conf_int().loc["density10"]
            rows.append(dict(info, adjusted=adjusted, status="estimated" if result.converged else "nonconvergent",
                             ratio=np.exp(result.params.density10), lo=np.exp(lo), hi=np.exp(hi)))

pd.DataFrame(rows).to_csv(tables / "ambulatory_demographics_exploratory.csv", index=False)
