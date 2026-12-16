"""Exploratory historical rhythm completions using a window-local Markov model."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from audit_missing_rhythm import WINDOW, baseline, fit_scenario, parent

STATES = {"nonAF": 0, "AF": 1}
STEP = 10.0
# One pseudo-transition and six pseudo-hours per state stabilize sparse histories.
PRIOR_EVENTS = 1.0
PRIOR_HOURS = 6.0


def transition_rates(rows, rng=None):
    exposure = np.zeros(2)
    events = np.zeros(2)
    for i, row in enumerate(rows):
        if row[2] not in STATES:
            continue
        state = STATES[row[2]]
        exposure[state] += row[1] - row[0]
        if i + 1 < len(rows) and rows[i + 1][2] in STATES and rows[i + 1][2] != row[2]:
            events[state] += 1
    shape = events + PRIOR_EVENTS
    rate = exposure + PRIOR_HOURS * 3600
    return shape / rate if rng is None else rng.gamma(shape, 1 / rate)


def bridge_path(duration, left, right, rates, rng):
    """Sample stepwise state assignments conditional on available boundary states."""
    rates = np.asarray(rates, dtype=float)
    count = int(np.ceil(duration / STEP))
    widths = np.full(count, duration / count)
    matrix = expm(np.array([[-rates[0], rates[0]], [rates[1], -rates[1]]]) * widths[0])
    stationary = np.array([rates[1], rates[0]]) / rates.sum()
    initial = stationary if left is None else matrix[left].copy()
    if right is None:
        future = np.ones((count, 2))
    else:
        future = np.empty((count, 2))
        future[-1] = matrix[:, right]
        for i in range(count - 2, -1, -1):
            future[i] = matrix @ future[i + 1]
    first = initial * future[0]
    if first.sum() <= 0:
        raise ValueError("No supported rhythm path")
    states = [int(rng.choice(2, p=first / first.sum()))]
    for i in range(1, count):
        probability = matrix[states[-1]] * future[i]
        states.append(int(rng.choice(2, p=probability / probability.sum())))
    return widths, states


def completed_features(record, onset, rng, *, sample_rates=False):
    start = onset - WINDOW
    data = record[(record.end_sec > start) & (record.start_sec < onset)].copy()
    rows = [(max(float(row.start_sec), start) - start, min(float(row.end_sec), onset) - start, row.rhythm)
            for row in data.itertuples()]
    if not rows or not np.isclose(sum(b - a for a, b, _ in rows), WINDOW, atol=1e-4, rtol=0):
        raise ValueError("History must have complete observation-state coverage")
    if any(abs(rows[i][1] - rows[i + 1][0]) > 1e-5 for i in range(len(rows) - 1)):
        raise ValueError("History intervals must be contiguous")
    rates = transition_rates(rows, rng if sample_rates else None)
    spans = [(a, b) for a, b, state in rows if state == "AF"]
    for i, (a, b, state) in enumerate(rows):
        if state != "unknown":
            continue
        left = STATES.get(rows[i - 1][2]) if i > 0 else None
        right = STATES.get(rows[i + 1][2]) if i + 1 < len(rows) else None
        widths, states = bridge_path(b - a, left, right, rates, rng)
        boundaries = np.r_[a, a + np.cumsum(widths)]
        spans.extend((float(boundaries[j]), float(boundaries[j + 1])) for j, v in enumerate(states) if v == 1)
    merged = baseline.merge_intervals(spans)
    burden = sum(b - a for a, b in merged) / WINDOW
    density = baseline.exact_density(merged, WINDOW) if 0 < burden < 1 else np.nan
    return burden, density


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    records = {key: baseline.collapse_adjacent_intervals(group)
               for key, group in pd.concat([holter, zenodo], ignore_index=True).groupby(["cohort", "patient", "record"])}
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    eligible = manifest[manifest.has_len_48h & (manifest.unk_frac_48h <= 0.05 + 1e-9)
                        & (manifest.max_contig_unk_sec_48h <= 300 + 1e-9)
                        & manifest.density_unk_as_nonaf_48h.notna()].copy()
    rng = np.random.default_rng(2026)
    rows = []
    for imputation in range(20):
        entries = []
        for row in eligible.itertuples():
            burden, density = completed_features(records[(row.cohort, row.raw_patient, row.record)], row.onset_sec, rng)
            entries.append(dict(cohort=row.cohort, patient_id=row.patient_id, burden=burden, density=density,
                                remaining_sec=row.remaining_sec, terminated=row.terminated))
        data = pd.DataFrame(entries)
        fit = fit_scenario(data)
        rows.append(dict(imputation=imputation + 1, mean_burden=data.burden.mean(),
                         mean_density=data.density.mean(), **fit))
        print(f"Completed imputation {imputation + 1}/20", flush=True)
    results = pd.DataFrame(rows)
    output = Path(__file__).resolve().parents[1] / "results"
    results.to_csv(output / "missing_rhythm_imputation.csv", index=False)
    if results[["hr", "lower", "upper"]].isna().any().any():
        raise ValueError("Cannot pool incomplete imputation fits")
    coefficients = np.log(results.hr)
    within = ((np.log(results.upper) - np.log(results.lower)) / (2 * 1.96)) ** 2
    between = coefficients.var(ddof=1)
    variance = within.mean() + (1 + 1 / len(results)) * between
    estimate = coefficients.mean()
    pd.DataFrame([dict(imputations=len(results), episodes=int(results.episodes.iloc[0]),
                       patients=int(results.patients.iloc[0]), pooled_hr=np.exp(estimate),
                       lower=np.exp(estimate - 1.96 * np.sqrt(variance)),
                       upper=np.exp(estimate + 1.96 * np.sqrt(variance)),
                       between_imputation_variance=between, mean_within_variance=within.mean())]).to_csv(
        output / "missing_rhythm_imputation_pooled.csv", index=False)


if __name__ == "__main__":
    main()
