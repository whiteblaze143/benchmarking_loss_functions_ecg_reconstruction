"""Exploratory Cox functional-form and Schoenfeld diagnostics on the frozen cohort."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from patsy import dmatrix, build_design_matrices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = pd.read_parquet(args.manifest)
    d = d[d.w6h_density.notna()].copy().reset_index(drop=True)
    d["density_10"] = d.w6h_density * 10
    d["burden_10"] = d.w6h_burden * 10
    specs = {"burden_adjusted": ["density_10", "burden_10"],
             "history_adjusted": ["density_10", "burden_10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur"]}
    ph_rows = []
    for label, cols in specs.items():
        frame = d[["remaining_sec", "terminated", "patient", "cohort"] + cols].dropna().copy()
        frame.remaining_sec = frame.remaining_sec.clip(lower=.001)
        model = CoxPHFitter(penalizer=1e-6)
        model.fit(frame, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
        ph = proportional_hazard_test(model, frame, time_transform="rank").summary
        for term, row in ph.iterrows():
            ph_rows.append({"model": label, "term": term, "test_statistic": row["test_statistic"], "p": row["p"], "episodes": len(frame), "patients": frame.patient.nunique()})
    pd.DataFrame(ph_rows).to_csv(args.output / "COX_SCHOENFELD_TESTS.csv", index=False)

    frame = d[["remaining_sec", "terminated", "patient", "cohort", "w6h_density", "burden_10"]].dropna().copy()
    frame.remaining_sec = frame.remaining_sec.clip(lower=.001)
    basis = dmatrix("bs(x, df=3, degree=3, include_intercept=False) - 1", {"x": frame.w6h_density}, return_type="dataframe")
    info = basis.design_info
    basis.columns = ["spline_1", "spline_2", "spline_3"]
    frame = pd.concat([frame.reset_index(drop=True), basis.reset_index(drop=True)], axis=1)
    fit_frame = frame.drop(columns="w6h_density")
    spline = CoxPHFitter(penalizer=1e-6)
    spline.fit(fit_frame, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
    linear_frame = frame.drop(columns=["spline_1", "spline_2", "spline_3"]).copy()
    linear = CoxPHFitter(penalizer=1e-6)
    linear.fit(linear_frame, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
    qs = np.quantile(frame.w6h_density, [.1, .5, .9])
    vectors = np.asarray(build_design_matrices([info], {"x": qs})[0])
    reference = vectors[1]
    beta = spline.params_.loc[["spline_1", "spline_2", "spline_3"]].to_numpy()
    # lifelines variance_matrix_ is model-based even when robust=True.
    rows = [{"density_quantile": q, "density": value, "hr_vs_median": float(np.exp((v-reference) @ beta)), "episodes": len(frame), "patients": frame.patient.nunique(), "spline_partial_aic": spline.AIC_partial_, "linear_partial_aic": linear.AIC_partial_} for q, value, v in zip([.1, .5, .9], qs, vectors)]
    pd.DataFrame(rows).to_csv(args.output / "COX_SPLINE_EXPLORATORY.csv", index=False)
    print(pd.DataFrame(ph_rows).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
