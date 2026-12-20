"""Fit and patient-bootstrap a two-period Cox density-by-time interaction."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter


def intervals(data, split):
    first = data.copy()
    first["start"] = 0.
    first["stop"] = np.minimum(first.remaining_sec, split)
    first["event"] = first.terminated.astype(int) * (first.remaining_sec <= split)
    first["density_late"] = 0.
    first["burden_late"] = 0.
    later = data[data.remaining_sec > split].copy()
    later["start"] = split
    later["stop"] = later.remaining_sec
    later["event"] = later.terminated.astype(int)
    later["density_late"] = later.density_10
    later["burden_late"] = later.burden_10
    return pd.concat([first, later], ignore_index=True)[["cohort", "start", "stop", "event", "density_10", "burden_10", "density_late", "burden_late"]]


def fit(data, split):
    model = CoxTimeVaryingFitter(penalizer=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(intervals(data, split), event_col="event", start_col="start", stop_col="stop", strata="cohort")
    return np.array([model.params_.density_10, model.params_.density_10 + model.params_.density_late, model.params_.density_late])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    d = pd.read_parquet(args.manifest)
    d = d[d.w6h_density.notna()].copy().reset_index(drop=True)
    d["density_10"] = d.w6h_density * 10
    d["burden_10"] = d.w6h_burden * 10
    d.remaining_sec = d.remaining_sec.clip(lower=.001)
    split = 1800.
    point = fit(d, split)
    rng = np.random.default_rng(args.seed)
    groups = {c: [g for _, g in part.groupby("patient", sort=True)] for c, part in d.groupby("cohort", sort=True)}
    estimates, failures = [], []
    for iteration in range(args.bootstrap):
        sample = pd.concat([pieces[i] for pieces in groups.values() for i in rng.integers(len(pieces), size=len(pieces))], ignore_index=True)
        try:
            estimates.append(fit(sample, split))
        except Exception as exc:
            failures.append({"iteration": iteration, "error": f"{type(exc).__name__}: {exc}"})
    q = np.quantile(estimates, [.025, .975], axis=0) if estimates else np.full((2, 3), np.nan)
    rows = []
    for i, term in enumerate(["density_early_hr", "density_late_hr", "late_vs_early_ratio"]):
        rows.append({"term": term, "estimate": np.exp(point[i]), "ci_low": np.exp(q[0, i]), "ci_high": np.exp(q[1, i]), "bootstrap_requested": args.bootstrap, "bootstrap_valid": len(estimates), "bootstrap_failures": len(failures), "episodes": len(d), "patients": d.patient.nunique(), "events_early": int(((d.remaining_sec <= split) & d.terminated).sum()), "events_late": int(((d.remaining_sec > split) & d.terminated).sum()), "seed": args.seed})
    pd.DataFrame(rows).to_csv(args.output / "COX_PIECEWISE_DENSITY.csv", index=False)
    pd.DataFrame(failures, columns=["iteration", "error"]).to_csv(args.output / "COX_PIECEWISE_FAILURES.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
