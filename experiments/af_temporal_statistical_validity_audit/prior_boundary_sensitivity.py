"""Sensitivity to prior AF durations whose onset was not observed."""
import argparse
from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("boundaries", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = pd.read_parquet(args.manifest)
    boundaries = pd.read_parquet(args.boundaries)
    boundaries = boundaries[boundaries.cohort != "ZENODO"]
    keys = ["cohort", "record", "onset_sec"]
    data = original.merge(boundaries[keys + ["prior_boundary_category"]], on=keys, how="left", validate="one_to_one")
    assert len(data) == 618 and data.prior_boundary_category.notna().all()
    data = data[data.w6h_density.notna()].copy()
    data["D_10"] = data.w6h_density * 10
    data["B_10"] = data.w6h_burden * 10
    models = {
        "burden_adjusted": ["D_10", "B_10"],
        "history_adjusted": ["D_10", "B_10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur"],
    }
    rows = []
    for population, frame in [("all_density_defined", data), ("prior_onset_confirmed", data[data.prior_boundary_category != "left_censored_onset_unknown"])]:
        for name, columns in models.items():
            selected = frame[["remaining_sec", "terminated", "patient", "cohort"] + columns].dropna().copy()
            selected["remaining_sec"] = selected.remaining_sec.clip(lower=0.001)
            fit = CoxPHFitter(penalizer=1e-6)
            fit.fit(selected, duration_col="remaining_sec", event_col="terminated", strata="cohort", cluster_col="patient", robust=True)
            s = fit.summary.loc["D_10"]
            rows.append({"population": population, "model": name, "episodes": len(selected), "patients": selected.patient.nunique(), "events": int(selected.terminated.sum()), "hr": s["exp(coef)"], "ci_low": s["exp(coef) lower 95%"], "ci_high": s["exp(coef) upper 95%"]})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
