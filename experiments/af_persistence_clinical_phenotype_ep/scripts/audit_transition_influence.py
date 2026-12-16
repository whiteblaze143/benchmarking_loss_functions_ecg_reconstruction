"""Patient bootstrap and leave-one-patient-out transition-rate sensitivity."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from fixed_baseline_transition_rates import baseline, build_observations


def estimate(group):
    sample = group[group.exposure_hours > 0]
    x = sm.add_constant(sample[["density", "burden"]] / 0.1, has_constant="add")
    if sample.transitions.sum() == 0 or np.linalg.matrix_rank(x) != x.shape[1]:
        return np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationWarning)
            fit = sm.GLM(sample.transitions, x, family=sm.families.Poisson(),
                         offset=np.log(sample.exposure_hours)).fit()
        value = float(fit.params["density"])
        return value if fit.converged and np.isfinite(value) else np.nan
    except (ValueError, np.linalg.LinAlgError, PerfectSeparationWarning, OverflowError):
        return np.nan


def summarize(group, repetitions=2200):
    groups = [frame for _, frame in group.groupby("patient_id", sort=True)]
    original = estimate(group)
    if not np.isfinite(original):
        raise ValueError("Original transition model is not estimable")
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(repetitions):
        chosen = rng.integers(len(groups), size=len(groups))
        sample = pd.concat([groups[index] for index in chosen], ignore_index=True)
        draws.append(estimate(sample))
    values = np.asarray(draws)
    valid = values[np.isfinite(values)]
    lower, upper = (np.quantile(valid, [0.025, 0.975])
                    if len(valid) >= 0.9 * repetitions else (np.nan, np.nan))
    leave_out = np.array([estimate(group[group.patient_id != patient]) for patient in group.patient_id.unique()])
    finite = leave_out[np.isfinite(leave_out)]
    return dict(patients=len(groups), recordings=len(group), events=int(group.transitions.sum()),
                log_rate_ratio=original, bootstrap_log_lower=lower, bootstrap_log_upper=upper,
                bootstrap_valid=len(valid), bootstrap_invalid=repetitions - len(valid),
                leave_out_valid=len(finite), leave_out_invalid=len(leave_out) - len(finite),
                leave_out_log_min=finite.min() if len(finite) else np.nan,
                leave_out_log_max=finite.max() if len(finite) else np.nan,
                max_patient_event_share=(group.groupby("patient_id").transitions.sum().max()
                                         / group.transitions.sum()))


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    data = build_observations(pd.concat([holter, zenodo], ignore_index=True))
    rows = []
    for cohort, hours in (("IRIDIA", 24), ("ZENODO", 48)):
        for state in ("AF", "nonAF"):
            group = data[(data.cohort == cohort) & (data.baseline_hours == hours)
                         & (data.state == state) & (data.exposure_hours > 0)]
            rows.append(dict(cohort=cohort, baseline_hours=hours, state=state, **summarize(group)))
            print(f"Completed {cohort} {hours}h {state}", flush=True)
    pd.DataFrame(rows).to_csv(
        Path(__file__).resolve().parents[1] / "results/fixed_transition_influence.csv", index=False)


if __name__ == "__main__":
    main()
