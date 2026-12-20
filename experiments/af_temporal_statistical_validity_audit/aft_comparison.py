"""Matched Cox and parametric AFT comparison with patient bootstrap."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, LogLogisticAFTFitter, LogNormalAFTFitter, WeibullAFTFitter
from lifelines.exceptions import ConvergenceWarning


def aft_frame(data):
    return pd.DataFrame({"time": data.remaining_sec.to_numpy()/60, "event": data.terminated.to_numpy(int),
                         "density10": data.w6h_density.to_numpy()*10, "burden10": data.w6h_burden.to_numpy()*10,
                         "IRIDIA": (data.cohort == "IRIDIA").to_numpy(int), "SHDB": (data.cohort == "SHDB").to_numpy(int)})


def fit_model(cls, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return cls(penalizer=1e-6).fit(frame, duration_col="time", event_col="event")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    d = pd.read_parquet(args.manifest)
    d = d[d.w6h_density.notna()].copy().reset_index(drop=True)
    assert len(d) == 452 and d.patient.nunique() == 106
    models = {"WeibullAFT": (WeibullAFTFitter, "lambda_"), "LogNormalAFT": (LogNormalAFTFitter, "mu_"), "LogLogisticAFT": (LogLogisticAFTFitter, "alpha_")}
    frame = aft_frame(d)
    results = []
    point = {}
    for name, (cls, parameter) in models.items():
        fitted = fit_model(cls, frame)
        point[name] = {"coefficient": float(fitted.params_.loc[(parameter, "density10")]), "aic": float(fitted.AIC_)}
    groups = {c: [g for _, g in part.groupby("patient", sort=True)] for c, part in d.groupby("cohort", sort=True)}
    rng = np.random.default_rng(args.seed)
    values = {name: [] for name in models}
    failures = []
    for rep in range(args.bootstrap):
        sample = pd.concat([parts[i] for parts in groups.values() for i in rng.integers(len(parts), size=len(parts))], ignore_index=True)
        sample_frame = aft_frame(sample)
        for name, (cls, parameter) in models.items():
            try:
                value = float(fit_model(cls, sample_frame).params_.loc[(parameter, "density10")])
                if not np.isfinite(value):
                    raise ValueError("nonfinite density coefficient")
                values[name].append(value)
            except Exception as exc:
                failures.append({"replicate": rep, "model": name, "error": f"{type(exc).__name__}: {exc}"})
        if (rep+1) % 50 == 0:
            print(f"bootstrap {rep+1}/{args.bootstrap}", flush=True)
    for name in models:
        q = np.quantile(values[name], [.025, .975]) if len(values[name]) >= 20 else [np.nan, np.nan]
        results.append({"model": name, "effect": "time_ratio_per_0.10_density", "estimate": np.exp(point[name]["coefficient"]),
                        "ci_low": np.exp(q[0]), "ci_high": np.exp(q[1]), "aic_full_likelihood": point[name]["aic"],
                        "episodes": len(d), "patients": d.patient.nunique(), "events": int(d.terminated.sum()),
                        "bootstrap_requested": args.bootstrap, "bootstrap_valid": len(values[name]), "seed": args.seed})
    x = d[["remaining_sec", "terminated", "patient", "cohort", "w6h_density", "w6h_burden"]].copy()
    x["density10"], x["burden10"] = x.pop("w6h_density")*10, x.pop("w6h_burden")*10
    cox = CoxPHFitter(penalizer=1e-6).fit(x, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
    row = cox.summary.loc["density10"]
    results.append({"model": "CoxPH", "effect": "hazard_ratio_per_0.10_density", "estimate": row["exp(coef)"],
                    "ci_low": row["exp(coef) lower 95%"], "ci_high": row["exp(coef) upper 95%"], "aic_full_likelihood": np.nan,
                    "episodes": len(d), "patients": d.patient.nunique(), "events": int(d.terminated.sum()),
                    "bootstrap_requested": 0, "bootstrap_valid": 0, "seed": args.seed})
    pd.DataFrame(results).to_csv(args.output / "SURVIVAL_MODEL_COMPARISON.csv", index=False)
    pd.DataFrame(failures, columns=["replicate", "model", "error"]).to_csv(args.output / "AFT_BOOTSTRAP_FAILURES.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
