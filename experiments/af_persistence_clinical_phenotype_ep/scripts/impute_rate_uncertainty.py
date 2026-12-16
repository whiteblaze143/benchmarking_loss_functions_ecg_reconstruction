"""Sample window-local transition rates and missing historical paths."""
from pathlib import Path
import numpy as np
import pandas as pd
from impute_missing_rhythm import baseline, completed_features, fit_scenario, parent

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
    rng = np.random.default_rng(2027)
    rows = []
    for imputation in range(40):
        entries = []
        for row in eligible.itertuples():
            burden, density = completed_features(records[(row.cohort, row.raw_patient, row.record)], row.onset_sec, rng, sample_rates=True)
            entries.append(dict(cohort=row.cohort, patient_id=row.patient_id, burden=burden, density=density,
                                remaining_sec=row.remaining_sec, terminated=row.terminated))
        data = pd.DataFrame(entries)
        fit = fit_scenario(data)
        rows.append(dict(imputation=imputation + 1, mean_burden=data.burden.mean(),
                         mean_density=data.density.mean(), **fit))
        print(f"Completed imputation {imputation + 1}/40", flush=True)
    results = pd.DataFrame(rows)
    output = Path(__file__).resolve().parents[1] / "results"
    results.to_csv(output / "missing_rhythm_rate_uncertainty.csv", index=False)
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
        output / "missing_rhythm_rate_uncertainty_pooled.csv", index=False)


if __name__ == "__main__":
    main()
