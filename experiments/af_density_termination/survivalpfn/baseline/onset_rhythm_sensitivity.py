"""Repeat the six-hour onset analysis with alternative rhythm endpoints."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

from run_all import FROZEN, HOUR, metrics

tables = Path(__file__).resolve().parent / "tables"
rhythms = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
unknown = {
    key: list(group[["start_sec", "end_sec"]].itertuples(index=False, name=None))
    for key, group in rhythms[rhythms.rhythm == "unknown"].groupby(["cohort", "record"])
}
bridged = pd.read_parquet(FROZEN / "stage2/runs_g0_continuity_nonsinus_gaps.parquet")
rows = []
for key, group in bridged.groupby(["cohort", "record"]):
    episodes = list(group.sort_values("onset_sec").itertuples())
    history = []
    for ep in episodes:
        onset = ep.onset_sec
        assert not history or history[-1][1] <= onset + 1e-6
        if not ep.boundary_censored_start and onset >= 6 * HOUR:
            data = metrics(history, unknown.get(key, []), onset - 6 * HOUR, onset)
            rows.append(dict(data, cohort=ep.cohort, patient=f"{ep.cohort}:{ep.patient}",
                             run=ep.run_id, duration=ep.dur_sec,
                             sinus=ep.terminates_to_confirmed_sinus,
                             terminated=not ep.boundary_censored_end and ep.next_rhythm_class != "UNKNOWN"))
        history.append((onset, ep.offset_sec))
alternative = pd.DataFrame(rows)
alternative.to_parquet(tables / "onset_nonsinus_features.parquet", index=False)
# Merge only touching AF annotation intervals. A prior unknown interval
# leaves the true onset unobserved, and an ensuing unknown interval censors.
source_rows = []
for key, group in rhythms.groupby(["cohort", "record"]):
    annotation = list(group.sort_values("start_sec").itertuples())
    blocks = []
    for j, r in enumerate(annotation):
        if r.rhythm != "AF":
            continue
        if blocks and j == blocks[-1][1] + 1:
            blocks[-1] = (blocks[-1][0], j)
        else:
            blocks.append((j, j))
    history = []
    for start_idx, end_idx in blocks:
        first, last = annotation[start_idx], annotation[end_idx]
        onset, offset = first.start_sec, last.end_sec
        if onset >= 6 * HOUR and start_idx and annotation[start_idx-1].rhythm != "unknown":
            data = metrics(history, unknown.get(key, []), onset-6*HOUR, onset)
            next_rhythm = annotation[end_idx+1] if end_idx+1 < len(annotation) else None
            terminated = next_rhythm is not None and next_rhythm.rhythm != "unknown"
            source_rows.append(dict(data, cohort=first.cohort, patient=f"{first.cohort}:{first.patient}",
                                    duration=offset-onset, terminated=terminated))
        history.append((onset, offset))
source = pd.DataFrame(source_rows)
source.to_parquet(tables / "onset_source_features.parquet", index=False)
native = pd.read_parquet(tables / "onset.parquet").query("hours == 6")
models = []
for name, source, endpoint, entry in [
    ("harmonized_offsets", native, "terminated", 0),
    ("source_annotation_offsets", source, "terminated", 0),
    ("non_sinus_continuity_offsets", alternative, "terminated", 0),
    ("documented_sinus_cause_specific", native[native.cohort != "IRIDIA"], "sinus", 0),
    ("offsets_delayed_entry_30s", native, "terminated", 30),
    ("offsets_delayed_entry_6min", native, "terminated", 360),
]:
    d = source[(source.status == "defined") & (source.duration > entry)].copy()
    outcome = d[endpoint] & d.terminated
    x = pd.DataFrame(dict(density_01=10*d.density, burden_01=10*d.burden,
                          log_runs=np.log1p(d.runs), log_recency=np.log1p(d.recency_sec)))
    info = dict(analysis=name, episodes=len(d), patients=d.patient.nunique(),
                events=int(outcome.sum()), entry_seconds=entry)
    if info["patients"] < 50 or info["events"] < 50:
        models.append(dict(info, status="insufficient support"))
        continue
    model = PHReg(d.duration, x, status=outcome.astype(int), strata=d.cohort,
                  entry=np.full(len(d), entry), ties="efron")
    fit = model.fit(groups=d.patient)
    lo, hi = fit.conf_int()[0]
    models.append(dict(info, status="fit", hr=np.exp(fit.params[0]),
                       ci_lo=np.exp(lo), ci_hi=np.exp(hi)))
pd.DataFrame(models).to_csv(tables / "onset_rhythm_sensitivity.csv", index=False)
