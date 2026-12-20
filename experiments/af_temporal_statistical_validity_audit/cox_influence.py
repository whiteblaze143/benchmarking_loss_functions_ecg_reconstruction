"""Patient and cohort deletion sensitivity without releasing patient identifiers."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


def fit(frame):
    columns = ["remaining_sec", "terminated", "patient", "cohort", "density_10", "burden_10"]
    x = frame[columns].copy()
    x.remaining_sec = x.remaining_sec.clip(lower=.001)
    cph = CoxPHFitter(penalizer=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cph.fit(x, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
    result = cph.summary.loc["density_10"]
    return {"episodes": len(x), "patients": x.patient.nunique(), "events": int(x.terminated.sum()),
            "hr": float(result["exp(coef)"]), "ci_low": float(result["exp(coef) lower 95%"]),
            "ci_high": float(result["exp(coef) upper 95%"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.manifest)
    data = data[data.w6h_density.notna()].copy()
    data["density_10"] = data.w6h_density * 10
    data["burden_10"] = data.w6h_burden * 10
    rows = [{"scope": "all", "omitted_cohort": "", **fit(data)}]
    failures = []
    patient_fits = []
    for patient in sorted(data.patient.unique()):
        sub = data[data.patient != patient]
        try:
            result = fit(sub)
            patient_fits.append(result["hr"])
        except Exception as exc:
            failures.append({"scope": "patient_deletion", "error": f"{type(exc).__name__}: {exc}"})
    for cohort in sorted(data.cohort.unique()):
        try:
            rows.append({"scope": "cohort_deletion", "omitted_cohort": cohort, **fit(data[data.cohort != cohort])})
        except Exception as exc:
            failures.append({"scope": "cohort_deletion", "error": f"{cohort}: {type(exc).__name__}: {exc}"})
    pd.DataFrame(rows).to_csv(args.output / "COX_COHORT_INFLUENCE.csv", index=False)
    summary = {"attempted_patient_deletions": data.patient.nunique(), "valid_patient_deletions": len(patient_fits),
               "failed_patient_deletions": sum(f["scope"] == "patient_deletion" for f in failures),
               "minimum_hr": np.min(patient_fits) if patient_fits else np.nan,
               "maximum_hr": np.max(patient_fits) if patient_fits else np.nan,
               "median_hr": np.median(patient_fits) if patient_fits else np.nan}
    pd.DataFrame([summary]).to_csv(args.output / "COX_PATIENT_INFLUENCE_SUMMARY.csv", index=False)
    pd.DataFrame(failures, columns=["scope", "error"]).to_csv(args.output / "COX_INFLUENCE_FAILURES.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
