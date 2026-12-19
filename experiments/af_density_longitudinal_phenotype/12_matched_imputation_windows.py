"""Paired density comparison under the two 95%-coverage unknown-time assumptions."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
spec = importlib.util.spec_from_file_location(
    "reliability", ROOT / "experiments/af_density_longitudinal_phenotype/01_zenodo_reliability_convergence.py")
reliability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reliability)

HORIZONS = (6, 12, 24, 48, 72)
COVERAGE_MIN = 0.95
BOOTSTRAPS = 5000
SEED = 20261228


def patient_bootstrap_ci(patient_values, rng):
    values = np.asarray(patient_values, dtype=float)
    if len(values) < 3:
        return np.nan, np.nan
    draws = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def main():
    people, _ = reliability.load_timelines()
    eligibility_rows, paired_rows = [], []
    for horizon_h in HORIZONS:
        duration = horizon_h * 3600.0
        window_rows = []
        for patient, (group, record_duration) in people.items():
            n_windows = int(np.floor((record_duration + reliability.TOL) / duration))
            for window_index in range(max(0, n_windows)):
                start = window_index * duration
                cov_non, burden_non, density_non = reliability.get_window(
                    group, start, duration, "unknown_as_nonAF")
                cov_af, burden_af, density_af = reliability.get_window(
                    group, start, duration, "unknown_as_AF")
                strict_cov, _, strict_density = reliability.get_window(
                    group, start, duration, "strict")
                eligible_non = (cov_non >= COVERAGE_MIN - 1e-10 and np.isfinite(density_non))
                eligible_af = (cov_af >= COVERAGE_MIN - 1e-10 and np.isfinite(density_af))
                window_rows.append({
                    "patient": str(patient), "window_index": window_index,
                    "eligible_unknown_as_nonAF": eligible_non,
                    "eligible_unknown_as_AF": eligible_af,
                    "density_unknown_as_nonAF": density_non if eligible_non else np.nan,
                    "density_unknown_as_AF": density_af if eligible_af else np.nan,
                    "coverage": min(cov_non, cov_af),
                    "strict_complete_density_defined": bool(
                        strict_cov >= 1 - 1e-10 and np.isfinite(strict_density)),
                })
        windows = pd.DataFrame(window_rows)
        eligible_non = windows[windows.eligible_unknown_as_nonAF]
        eligible_af = windows[windows.eligible_unknown_as_AF]
        common = windows[windows.eligible_unknown_as_nonAF & windows.eligible_unknown_as_AF].copy()
        patients_non = set(eligible_non.patient)
        patients_af = set(eligible_af.patient)
        patients_common = set(common.patient)
        eligibility_rows.append({
            "horizon_h": horizon_h,
            "candidate_windows": len(windows),
            "eligible_windows_unknown_as_nonAF": len(eligible_non),
            "eligible_windows_unknown_as_AF": len(eligible_af),
            "common_density_defined_windows": len(common),
            "windows_only_unknown_as_nonAF": int(
                (windows.eligible_unknown_as_nonAF & ~windows.eligible_unknown_as_AF).sum()),
            "windows_only_unknown_as_AF": int(
                (windows.eligible_unknown_as_AF & ~windows.eligible_unknown_as_nonAF).sum()),
            "patients_eligible_unknown_as_nonAF": len(patients_non),
            "patients_eligible_unknown_as_AF": len(patients_af),
            "patients_with_matched_windows": len(patients_common),
            "patients_only_unknown_as_nonAF": len(patients_non - patients_af),
            "patients_only_unknown_as_AF": len(patients_af - patients_non),
            "strict_complete_density_defined_windows": int(
                windows.strict_complete_density_defined.sum()),
            "strict_complete_density_defined_patients": int(
                windows.loc[windows.strict_complete_density_defined, "patient"].nunique()),
        })
        common["density_difference_AF_minus_nonAF"] = (
            common.density_unknown_as_AF - common.density_unknown_as_nonAF)
        common["coverage_stratum"] = np.where(
            common.coverage >= 1 - 1e-10, "complete_known", "partial_unknown")
        rng = np.random.default_rng(SEED + horizon_h)
        for stratum in ("all_matched", "complete_known", "partial_unknown"):
            subset = common if stratum == "all_matched" else common[common.coverage_stratum == stratum]
            patient_mean = subset.groupby("patient").density_difference_AF_minus_nonAF.mean()
            ci_low, ci_high = patient_bootstrap_ci(patient_mean.to_numpy(), rng)
            paired_rows.append({
                "horizon_h": horizon_h, "coverage_stratum": stratum,
                "n_matched_windows": len(subset), "n_matched_patients": len(patient_mean),
                "mean_patient_paired_density_difference": (
                    float(patient_mean.mean()) if len(patient_mean) else np.nan),
                "ci_low": ci_low, "ci_high": ci_high,
                "median_patient_paired_density_difference": (
                    float(patient_mean.median()) if len(patient_mean) else np.nan),
            })
    OUT.mkdir(parents=True, exist_ok=True)
    eligibility = pd.DataFrame(eligibility_rows)
    paired = pd.DataFrame(paired_rows)
    eligibility.to_csv(OUT / "zenodo_matched_imputation_eligibility_v1.csv", index=False)
    paired.to_csv(OUT / "zenodo_matched_imputation_density_difference_v1.csv", index=False)
    print("Eligibility by duration:")
    print(eligibility.to_string(index=False))
    print("Paired density differences, AF imputation minus non-AF imputation:")
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
