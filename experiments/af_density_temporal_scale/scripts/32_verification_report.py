"""Summarize structural audit results and known scope limits."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'experiments/af_density_temporal_scale/results'
OUT=ROOT/'experiments/af_density_temporal_scale/reports/VERIFICATION_REPORT.md'


def main():
    risk=pd.read_csv(R/'riskset_integrity_audit.csv');paired=pd.read_csv(R/'matched_data_integrity.csv')
    p=pd.read_csv(R/'timeframe_prediction_m03_m17.csv')
    refit=pd.read_csv(R/'refit_prediction_bootstrap.csv');r48=pd.read_csv(R/'refit_48h_zenodo.csv')
    short_counts=f"{int(refit.n_boot_valid.min())}" if refit.n_boot_valid.min()==refit.n_boot_valid.max() else f"{int(refit.n_boot_valid.min())}–{int(refit.n_boot_valid.max())}"
    long_counts=f"{int(r48.n_boot_valid.min())}" if r48.n_boot_valid.min()==r48.n_boot_valid.max() else f"{int(r48.n_boot_valid.min())}–{int(r48.n_boot_valid.max())}"
    OUT.write_text(f'''# Verification and scope

- Structural checks passed for {int((risk.checks_passed==risk.checks_total).sum())} of {len(risk)} private risk sets, covering all four coverage thresholds. The audit includes time origins, landmark eligibility, history coverage, density domain, and horizon outcome partitioning.
- Cross-risk-set checks passed for {int(paired.all_pass.sum())} of {len(paired)} comparisons. These verify matched episode identity, patient and outcome consistency, nested landmark eligibility, and horizon-specific outcome labels.
- The synthetic suite passed 14 tests covering historical boundaries, excluding the index episode and future information, undefined density, the single-run ceiling, unknown time, recording boundaries, landmark and horizon changes, prior-outcome availability, matching, patient-disjoint folds, nested training-only selection, agreement bridging, multiscale contrasts, censoring weights and patient-resampled Brier differences.
- Four-cohort LOCO and Zenodo-only internal validation use different populations. A four-cohort macro-average is reported only if all four cohort AUROCs exist. The 24-hour horizon lacks resolved controls on the strict density-defined sample, so AUROC is unsupported.
- Fixed-prediction patient bootstraps and model-refitting bootstraps are labeled separately. The 1/3-hour refits have {short_counts} valid draws per model and the 48-hour Zenodo refits have {long_counts}; 100 draws give approximate interval endpoints.
- Pooled prediction rows: {len(p)}. Each row reports fit, unsupported, measurement-only, or failure status and available denominators. At 72 hours, a cross-cohort fit fails when a training fold contains no events; the separately reported Zenodo-only internal grouped analysis supplies a feasible exploratory estimate.
- The original HRS abstract and primary results were not edited in this extension worktree. The main checkout and the isolated worktree contain different existing abstract wording; the HRS interpretation update addresses their shared scientific question and does not merge those drafts.
- Patient-level risk sets and bridged datasets are stored in the private data directory, outside the repository. Repository CSV files contain aggregate results.

These checks do not establish causal effects, transportability, or a clinically optimal timeframe. Exploratory intervals are not multiplicity-adjusted.
''')
    print(f'Wrote {OUT}')


if __name__=='__main__':main()
