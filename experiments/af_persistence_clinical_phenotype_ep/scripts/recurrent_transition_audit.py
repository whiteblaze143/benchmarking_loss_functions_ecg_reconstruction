"""Aggregate alternating rhythm intervals with observation-aware boundaries."""
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import WeibullFitter

from audit_fixed_baseline import baseline, parent

STATES = ("AF", "nonAF")
EPS = 1e-6


def intervals(record):
    """Yield observed intervals and confirmed transitions, with unknown boundaries censored."""
    rows = list(record[["start_sec", "end_sec", "rhythm"]].itertuples(index=False, name=None))
    for i, (start, end, rhythm) in enumerate(rows):
        if rhythm not in STATES:
            continue
        previous = rows[i - 1] if i else None
        following = rows[i + 1] if i + 1 < len(rows) else None
        known_entry = (previous is not None and previous[2] in STATES and previous[2] != rhythm
                       and abs(previous[1] - start) <= EPS)
        event = (following is not None and following[2] in STATES and following[2] != rhythm
                 and abs(following[0] - end) <= EPS)
        yield dict(state=rhythm, duration_sec=end - start, known_entry=known_entry, event=event)


def rate_interval(group, repetitions=2200):
    patient = group.groupby("patient_id")[["duration_sec", "event"]].sum()
    values = patient.to_numpy(dtype=float)
    rng = np.random.default_rng(2026)
    idx = rng.integers(len(values), size=(repetitions, len(values)))
    samples = values[idx].sum(axis=1)
    estimates = samples[:, 1] / (samples[:, 0] / 3600)
    return np.quantile(estimates, [0.025, 0.975])


def fit_weibull(group):
    # Exact durations require a witnessed entry. Unknown exits remain right-censored.
    sample = group[group.known_entry]
    if len(sample) < 10 or sample.event.sum() < 5:
        return np.nan, np.nan, False
    fit = WeibullFitter().fit(sample.duration_sec / 3600, event_observed=sample.event)
    return fit.rho_, fit.lambda_, True


def aggregate(records):
    rows = []
    for (cohort, state), group in records.groupby(["cohort", "state"]):
        total_hours = group.duration_sec.sum() / 3600
        lower, upper = rate_interval(group)
        shape, scale, fitted = fit_weibull(group)
        rows.append(dict(
            cohort=cohort, state=state, intervals=len(group), patients=group.patient_id.nunique(),
            known_entries=int(group.known_entry.sum()), confirmed_transitions=int(group.event.sum()),
            right_censored=int((~group.event).sum()), observed_hours=total_hours,
            transitions_per_observed_hour=group.event.sum() / total_hours,
            bootstrap_lower=lower, bootstrap_upper=upper,
            exact_entry_intervals=int(group.known_entry.sum()),
            exact_entry_events=int((group.known_entry & group.event).sum()),
            weibull_shape=shape, weibull_scale_hours=scale, weibull_fitted=fitted,
        ))
    return pd.DataFrame(rows)


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    all_intervals = pd.concat([holter, zenodo], ignore_index=True)
    rows = []
    for (cohort, patient, record), group in all_intervals.groupby(["cohort", "patient", "record"], sort=True):
        canonical = baseline.collapse_adjacent_intervals(group)
        rows.extend(dict(cohort=cohort, patient_id=f"{cohort}:{patient}", **row)
                    for row in intervals(canonical))
    output = Path(__file__).resolve().parents[1] / "results/recurrent_transition_summary.csv"
    aggregate(pd.DataFrame(rows)).to_csv(output, index=False)


if __name__ == "__main__":
    main()
