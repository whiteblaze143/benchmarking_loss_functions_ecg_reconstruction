"""Fixed-baseline density and subsequent observed rhythm transition rates."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from audit_fixed_baseline import baseline
from recurrent_transition_audit import EPS, STATES


def followup_states(record, cutoff):
    """Count transitions strictly after the cutoff, retaining observed partial intervals."""
    rows = list(record[["start_sec", "end_sec", "rhythm"]].itertuples(index=False, name=None))
    result = {state: {"exposure_hours": 0.0, "transitions": 0} for state in STATES}
    for index, (start, end, state) in enumerate(rows):
        if state not in STATES or end <= cutoff:
            continue
        result[state]["exposure_hours"] += (end - max(start, cutoff)) / 3600
        if index + 1 < len(rows):
            following = rows[index + 1]
            if following[2] in STATES and following[2] != state and abs(following[0] - end) <= EPS:
                result[state]["transitions"] += 1
    return result


def build_observations(intervals):
    output = []
    for (cohort, patient, record_id), group in intervals.groupby(["cohort", "patient", "record"], sort=True):
        record = baseline.collapse_adjacent_intervals(group)
        start, end = record.start_sec.min(), record.end_sec.max()
        for hours in (24, 48, 72):
            cutoff = start + hours * 3600
            if cutoff >= end:
                continue
            af, _, unknown, spans, _ = baseline.clip_window_intervals(record, start, cutoff)
            if unknown / (hours * 3600) > 0.05 + 1e-9 or not 0 < af < hours * 3600:
                continue
            density = baseline.exact_density(baseline.merge_intervals(spans), hours * 3600)
            if not np.isfinite(density):
                continue
            after = followup_states(record, cutoff)
            for state, values in after.items():
                output.append(dict(
                    cohort=cohort, patient_id=f"{cohort}:{patient}", record=record_id,
                    baseline_hours=hours, state=state, density=density,
                    burden=af / (hours * 3600), **values,
                ))
    return pd.DataFrame(output)


def fit(group):
    sample = group[group.exposure_hours > 0].copy()
    common = dict(recordings=len(sample), patients=sample.patient_id.nunique(),
                  observed_hours=sample.exposure_hours.sum(), transitions=int(sample.transitions.sum()),
                  patients_with_transition=sample.loc[sample.transitions > 0, "patient_id"].nunique())
    if common["patients"] < 10 or common["transitions"] < 10:
        return dict(**common, status="insufficient_support")
    x = sm.add_constant(sample[["density", "burden"]] / 0.1, has_constant="add")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        return dict(**common, status="rank_deficient")
    model = sm.GLM(sample.transitions, x, family=sm.families.Poisson(), offset=np.log(sample.exposure_hours))
    try:
        fitted = model.fit(cov_type="cluster", cov_kwds={"groups": sample.patient_id})
    except (ValueError, np.linalg.LinAlgError) as error:
        return dict(**common, status="fit_failed", failure_type=type(error).__name__)
    return dict(**common, status="exploratory", converged=bool(fitted.converged),
                log_rate_ratio=float(fitted.params["density"]),
                cluster_se=float(fitted.bse["density"]),
                rate_ratio=float(np.exp(fitted.params["density"])),
                rate_ratio_lower=float(np.exp(fitted.params["density"] - 1.96 * fitted.bse["density"])),
                rate_ratio_upper=float(np.exp(fitted.params["density"] + 1.96 * fitted.bse["density"])))


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    data = build_observations(pd.concat([holter, zenodo], ignore_index=True))
    rows = [dict(cohort=cohort, baseline_hours=hours, state=state, **fit(group))
            for (cohort, hours, state), group in data.groupby(["cohort", "baseline_hours", "state"])]
    pd.DataFrame(rows).to_csv(
        Path(__file__).resolve().parents[1] / "results/fixed_baseline_transition_rates.csv", index=False)


if __name__ == "__main__":
    main()
