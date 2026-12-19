"""Paired patient bootstrap with a fixed cohort denominator."""
import numpy as np


def macro_delta(strata, score):
    values = [score(left, right) for left, right in strata]
    return float(np.mean(values)) if values and np.isfinite(values).all() else np.nan


def paired_macro_bootstrap(cohort, patient, score, repetitions=1000, seed=2026):
    """Score receives identical row indices for both arms and their cohort index."""
    groups = []
    for label in np.unique(cohort):
        rows = np.flatnonzero(cohort == label)
        groups.append([rows[patient[rows] == p] for p in np.unique(patient[rows])])
    point = macro_delta([(np.concatenate(g), i) for i, g in enumerate(groups)], score)
    if not np.isfinite(point):
        raise ValueError("The complete cohort set must support the paired point estimate")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        strata = [(np.concatenate([g[j] for j in rng.integers(len(g), size=len(g))]), i)
                  for i, g in enumerate(groups)]
        delta = macro_delta(strata, score)
        if np.isfinite(delta):
            draws.append(delta)
    interval = np.quantile(draws, [.025, .975]) if len(draws) >= .9 * repetitions else [np.nan, np.nan]
    return point, *map(float, interval), float(np.mean(np.asarray(draws) > 0)) if draws else np.nan, len(draws)
