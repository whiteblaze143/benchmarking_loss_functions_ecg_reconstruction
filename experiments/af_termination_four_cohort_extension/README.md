# Four-Cohort AF Termination Survival Benchmark (Zenodo Extension)

Extension of the locked 3-cohort Holter AF termination survival benchmark (`IRIDIA`, `LTAFDB`, `SHDB`; `n = 618`) to `ZENODO` v6 (`10.5281/zenodo.23921320`; strict `gap = 10 s`: `n = 116` / `16` pts; unified `n = 734` / `217` pts).

- **Branch:** `feat/four-cohort-zenodo-extension`
- **Master Report:** `reports/FOUR_COHORT_MASTER_REPORT.md`
- **Tests:** `tests/test_four_cohort_extension.py` (`25/25` passing)
- **Raw/Patient Data Boundary:** Zero `.mat`, `.xlsx`, `per_patient*`, or patient-level `.parquet` files inside Git; local artifacts stored outside repo in `/data/mithunmanivannan/datasets/zenodo_23921320/four_cohort_extension_local/`.
