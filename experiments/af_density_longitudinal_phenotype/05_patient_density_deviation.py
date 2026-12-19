"""Descriptive deviations from a fixed first-48-hour density reference."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
spec = importlib.util.spec_from_file_location("multimetric", ROOT / "experiments/af_density_longitudinal_phenotype/03_multimetric_independent_window.py")
metric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metric)

SCENARIOS = (("strict", 1.0, None),
             ("cov95_unknown_as_nonAF", .95, "unknown_as_nonAF"),
             ("cov95_unknown_as_AF", .95, "unknown_as_AF"))


def run():
    data = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    rows = []
    for patient, group in data.groupby("patient", sort=True):
        group = group.reset_index(drop=True)
        duration = float(group.end_sec.iloc[-1])
        for label, coverage_min, fill in SCENARIOS:
            baseline = metric.one_window(group, 0.0, 48 * 3600.0, fill)
            baseline_24h = [metric.one_window(group, i * 24 * 3600.0, 24 * 3600.0, fill)
                           for i in (0, 1)]
            baseline_ok = baseline["coverage"] >= coverage_min - 1e-10
            baseline_density = baseline["metrics"]["charitos_density"] if baseline_ok else np.nan
            pair_densities = [w["metrics"]["charitos_density"]
                              if w["coverage"] >= coverage_min - 1e-10 else np.nan
                              for w in baseline_24h]
            baseline_pair_disagreement = (abs(pair_densities[0] - pair_densities[1])
                                          if all(np.isfinite(pair_densities)) else np.nan)
            if not np.isfinite(baseline_density):
                continue
            for hours in (24, 48):
                length = hours * 3600.0
                start = 48 * 3600.0
                k = 0
                while start + length <= duration + 1e-5:
                    window = metric.one_window(group, start, length, fill)
                    ok = window["coverage"] >= coverage_min - 1e-10
                    density = window["metrics"]["charitos_density"] if ok else np.nan
                    rows.append({
                        "patient": patient, "scenario": label, "window_hours": hours,
                        "window_index_after_baseline": k, "baseline_density": baseline_density,
                        "followup_density": density,
                        "density_deviation": density - baseline_density if np.isfinite(density) else np.nan,
                        "baseline_burden": baseline["metrics"]["af_burden"],
                        "baseline_24h_pair_disagreement": baseline_pair_disagreement,
                        "followup_burden": window["metrics"]["af_burden"] if ok else np.nan,
                        "baseline_state": baseline["state"], "followup_state": window["state"] if ok else "insufficient_coverage",
                        "followup_coverage": window["coverage"],
                    })
                    k += 1
                    start += length
    private = pd.DataFrame(rows)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    private.to_parquet(PRIVATE / "patient_density_deviation_private.parquet", index=False)
    summaries = []
    for (scenario, hours), frame in private.groupby(["scenario", "window_hours"], sort=True):
        eligible = frame[frame.followup_density.notna()]
        per_patient = eligible.groupby("patient").agg(
            median_deviation=("density_deviation", "median"),
            median_abs_deviation=("density_deviation", lambda x: float(np.median(np.abs(x)))),
            n_windows=("density_deviation", "size"),
            baseline_density=("baseline_density", "first"),
        )
        summaries.append({
            "scenario": scenario, "window_hours": int(hours),
            "n_patients_with_defined_baseline": int(frame.patient.nunique()),
            "n_patients_with_defined_followup": int(eligible.patient.nunique()),
            "n_followup_windows": len(eligible),
            "n_followup_windows_with_undefined_density": int(frame.followup_density.isna().sum()),
            "median_patient_median_signed_deviation": float(per_patient.median_deviation.median()) if len(per_patient) else np.nan,
            "median_patient_median_absolute_deviation": float(per_patient.median_abs_deviation.median()) if len(per_patient) else np.nan,
            "median_patient_followup_window_count": float(per_patient.n_windows.median()) if len(per_patient) else np.nan,
        })
    summary = pd.DataFrame(summaries)
    reliability_rows = []
    rng = np.random.default_rng(20261223)
    for (scenario, hours), frame in private.groupby(["scenario", "window_hours"], sort=True):
        eligible = frame[frame.followup_density.notna()]
        patient = eligible.groupby("patient").agg(
            baseline_pair_disagreement=("baseline_24h_pair_disagreement", "first"),
            median_abs_deviation=("density_deviation", lambda x: float(np.median(np.abs(x)))),
        ).dropna()
        rho = (float(spearmanr(patient.baseline_pair_disagreement,
                               patient.median_abs_deviation).statistic)
               if len(patient) >= 3 and patient.baseline_pair_disagreement.nunique() > 1
               and patient.median_abs_deviation.nunique() > 1 else np.nan)
        draws = []
        if len(patient) >= 3:
            vals = patient.to_numpy(float)
            for _ in range(5000):
                sample = vals[rng.integers(0, len(vals), len(vals))]
                if np.ptp(sample[:, 0]) and np.ptp(sample[:, 1]):
                    draws.append(float(spearmanr(sample[:, 0], sample[:, 1]).statistic))
        reliability_rows.append({
            "scenario": scenario,
            "window_hours": int(hours),
            "n_patients_with_defined_48h_baseline": int(frame.patient.nunique()),
            "n_patients_with_defined_baseline_pair_and_followup": len(patient),
            "median_24h_baseline_pair_disagreement": float(patient.baseline_pair_disagreement.median()) if len(patient) else np.nan,
            "median_later_absolute_deviation": float(patient.median_abs_deviation.median()) if len(patient) else np.nan,
            "spearman_baseline_pair_disagreement_vs_later_deviation": rho,
            "spearman_ci_low": float(np.quantile(draws, .025)) if draws else np.nan,
            "spearman_ci_high": float(np.quantile(draws, .975)) if draws else np.nan,
        })
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "zenodo_patient_density_deviation_summary.csv", index=False)
    reliability = pd.DataFrame(reliability_rows)
    reliability.to_csv(OUT / "zenodo_patient_density_baseline_reliability.csv", index=False)
    print(summary.to_string(index=False))
    print(reliability.to_string(index=False))


if __name__ == "__main__":
    run()
