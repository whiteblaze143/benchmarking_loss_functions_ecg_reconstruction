"""Disjoint-placement corroboration of full-record duration convergence."""
from pathlib import Path
import importlib.util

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
HORIZONS = (6, 12, 24, 36, 48, 72, 96, 120, 144)
SCENARIOS = (("unknown_as_nonAF", "unknown_as_nonAF"),
             ("unknown_as_AF", "unknown_as_AF"))
BOOTSTRAPS = 1000
SEED = 20261222


def summarize_patient(g, horizon, fill):
    end = float(g.end_sec.iloc[-1])
    duration = horizon * 3600.0
    reference = metric.one_window(g, 0.0, end, fill)
    reference_coverage = reference["coverage"]
    ref_ok = reference_coverage >= .95 - 1e-10
    ref_density = reference["metrics"]["charitos_density"] if ref_ok else np.nan
    starts = np.arange(0.0, end - duration + 1e-5, duration) if end >= duration else []
    values, errors = [], []
    for start in starts:
        window = metric.one_window(g, float(start), duration, fill)
        if window["coverage"] < .95 - 1e-10:
            continue
        value = window["metrics"]["charitos_density"]
        if np.isfinite(value):
            values.append(float(value))
            if np.isfinite(ref_density):
                errors.append(abs(float(value)-float(ref_density)))
    return {"reference_density": ref_density,
            "n_candidate_disjoint_windows": len(starts),
            "n_defined_disjoint_windows": len(values),
            "n_disjoint_density_errors": len(errors),
            "median_disjoint_density": float(np.median(values)) if values else np.nan,
            "disjoint_placement_range": float(np.ptp(values)) if len(values)>1 else np.nan,
            "median_disjoint_abs_error": float(np.median(errors)) if errors else np.nan}


def main():
    data = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    patient_rows = []
    for patient, group in data.groupby("patient", sort=True):
        g = group.reset_index(drop=True)
        for horizon in HORIZONS:
            for name, fill in SCENARIOS:
                patient_rows.append({"patient": str(patient), "horizon_h": horizon,
                                     "scenario": name, **summarize_patient(g, horizon, fill)})
    patients = pd.DataFrame(patient_rows)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    patients.to_parquet(PRIVATE / "disjoint_duration_convergence_patient_summaries_private.parquet", index=False)
    rows = []
    rng = np.random.default_rng(SEED)
    for (horizon, scenario), frame in patients.groupby(["horizon_h", "scenario"], sort=True):
        eligible = frame[frame.median_disjoint_abs_error.notna()]
        matched = frame[frame.reference_density.notna() & frame.median_disjoint_density.notna()]
        rho = (float(spearmanr(matched.reference_density, matched.median_disjoint_density).statistic)
               if len(matched)>=3 and np.ptp(matched.reference_density)>0 and np.ptp(matched.median_disjoint_density)>0 else np.nan)
        values = eligible.median_disjoint_abs_error.to_numpy(float)
        draws = [np.median(values[rng.integers(0,len(values),len(values))]) for _ in range(BOOTSTRAPS)] if len(values)>=3 else []
        contribution = eligible.n_defined_disjoint_windows.to_numpy(float)
        eff = float(contribution.sum()**2 / np.square(contribution).sum()) if np.square(contribution).sum()>0 else np.nan
        rows.append({"horizon_h": int(horizon), "scenario": scenario,
                     "n_reference_density_defined": int(frame.reference_density.notna().sum()),
                     "n_patients_in_rank_comparison": int(len(matched)),
                     "n_patients_with_disjoint_density_error": len(eligible),
                     "n_candidate_disjoint_windows": int(frame.n_candidate_disjoint_windows.sum()),
                     "n_defined_disjoint_windows": int(frame.n_defined_disjoint_windows.sum()),
                     "effective_patients_by_disjoint_window_contribution": eff,
                     "median_patient_median_abs_error": float(np.median(values)) if len(values) else np.nan,
                     "error_ci_low": float(np.quantile(draws,.025)) if draws else np.nan,
                     "error_ci_high": float(np.quantile(draws,.975)) if draws else np.nan,
                     "spearman_reference_vs_median_disjoint_density": rho,
                     "median_patient_disjoint_placement_range": float(frame.disjoint_placement_range.median())})
    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "zenodo_duration_convergence_disjoint.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
