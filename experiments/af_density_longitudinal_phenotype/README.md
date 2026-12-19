# AF-density longitudinal phenotype analyses

This directory contains the exploratory analyses supporting the reports in `experiments/af_density_continuity_v5/reports/`. The frozen definitions and scope are in `docs/science-superpowers/plans/2026-12-17-af-density-longitudinal-phenotype-plan.md`; `SOURCE_MANIFEST.csv` records checksums and roles of the source inputs and shared analysis dependencies.

## Data and access

The Zenodo mapped timeline is an existing local aggregate interval table. It uses the empirically confirmed `AF_annotation` mapping (0=non-AF, 1=AF); unknown intervals remain unknown in strict analyses. Subject-level block tables and refit draw-level files stay outside Git. Only aggregate outputs are in `results/`. No PPG signal is used by these AF-density analyses.

## Analysis scripts

- `01_zenodo_reliability_convergence.py`, `03_multimetric_independent_window.py`: nonoverlapping-window reliability and multimetric ICCs.
- `04_multimetric_duration_convergence.py`, `09_disjoint_duration_convergence.py`: shifted and disjoint monitoring-duration comparisons.
- `06_conditional_surrogate.py`: constrained gap-placement reference, patient-grouped prediction, and patient-cluster summary of observed density versus surrogate expectation. `--summarize-only` reads the existing private surrogate rows and does not regenerate the surrogate layouts.
- `12_matched_imputation_windows.py`: compares unknown-as-non-AF and unknown-as-AF density on identical disjoint windows and matched patient sets, and reports scenario-specific eligibility.
- `13_zenodo_density_did.py`: calculates the density-specific difference-in-differences from existing paired M03 patient-bootstrap draws; it does not refit models.
- `14_publication_figures.py`: generates six manuscript draft figures from aggregate CSV outputs only.
- `07_incremental_zenodo_metric_pairs.py`, `08_incremental_zenodo_refit_bootstrap.py`: matched original-cohort training comparisons; M03 paired refits are computationally heavier.
- `02_future_window_feasibility.py`: fixed 0–48 h to 48–96 h support audit only; it does not fit a future-outcome model.
- `05_patient_density_deviation.py`: descriptive baseline and later disjoint-window summaries. `11_density_deviation_future_associations.py` adds exploratory, lagged, patient-clustered outcomes; row-level flow and paired windows remain outside Git, with aggregate flow, exposure, and association tables in `results/`.
- `10_aggregate_zenodo_baseline_characteristics.py`: aggregate-only workbook summary and ID-to-file-name reconciliation.

Corrected surrogate outputs use the `_v2` suffix; earlier unversioned files are retained as historical v1 outputs. The fixed-effects association outputs and parameterization check use the `_v2` suffix. Matched-imputation outputs are `zenodo_matched_imputation_eligibility_v1.csv` and `zenodo_matched_imputation_density_difference_v1.csv`; the paired Zenodo contrast is `zenodo_density_specific_increment_did_v1.csv`. All public result files contain aggregate statistics only.

The synthetic surrogate constraints can be checked with `/home/mithunmanivannan/.venv/bin/python -m pytest -q experiments/af_density_longitudinal_phenotype/test_conditional_surrogate.py` in the project environment. These checks validate the generator constraints, not clinical annotation validity or model performance.
