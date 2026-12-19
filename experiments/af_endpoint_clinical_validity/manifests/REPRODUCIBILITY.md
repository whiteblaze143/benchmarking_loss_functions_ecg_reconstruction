# Reproducibility and investigation ledger

- Date: 2026-12-19. Source revision: `c730e14c` from `origin/main`; work isolated on `feat/af-endpoint-clinical-validity`.
- Authorization: user asked to run the explicitly proposed analyses and prepare the most defensible interpretation. The outcome and comparisons are exploratory because earlier results had already been inspected. They are not preregistered confirmatory analyses.
- Clinical scope: retrospective, annotated AF/nonAF/unknown rhythm trajectories from three Holter cohorts and separate Vilnius wearable ECG. Patient identifiers are cohort-prefixed; patient overlap across source datasets cannot be established from those identifiers alone. No individual-level data, waveform, reviewer key or model predictions are included in this repository.
- Source inputs: prior private canonical rhythm cache `/data/mithunmanivannan/datasets/zenodo_23921320/final_clinical_inference_local/canonical_timelines.parquet`, Holter and Vilnius manifests under `/data/mithunmanivannan/datasets/zenodo_23921320/four_cohort_extension_local`, and the prior public code/results in `experiments/af_density_final_clinical_inference` and `experiments/af_density_estimand_validity_audit`. Exact file fingerprints are in INPUT_SHA256.txt. Local ECG files are read only for blinded reviewer packets; their patient-linked inventory remains private.
- Private derived data: `/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local`. `blinded_review_v2/` contains images and the blank clinician form; the separate `blinded_review_key_v2_PRIVATE.csv` identifies sources and must not be shared with the blinded reviewer or committed.
- Seed: 20261219 for matching-independent patient bootstrap and packet selection; inherited predictor fitting uses seed 2026. Patient draws are within cohort. Prediction intervals resample held-out patients with fixed predictions, not training refits. Association intervals are 500 patient-cluster model refits.
- Environment: Python 3.12.3; numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, lifelines 0.30.3, scikit-learn 1.8.0, torch 2.6.0+cu124, wfdb 4.3.0, h5py 3.14.0, matplotlib 3.10.8. CPU run with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
- Skill ledger: Science Superpowers — Thesis 0.1.1, read using local installed SKILL.md files: using-science-superpowers, executing-analysis, clinical-data-auditing, statistical-estimand-definition, verifying-results-before-claiming, interpreting-clinical-results, requesting-red-team-review, maintaining-research-provenance and reporting-and-archiving-findings. Protocol and statistical checks include self-review. A separately dispatched read-only reviewer challenged the code and interpretation; see reports/REVIEW_AND_LIMITATIONS.md. Clinical ECG adjudication remains pending.

## Reproduction commands

From the repository root, using the environment above:

```bash
PYTHON=/home/mithunmanivannan/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$PYTHON -m pytest -q experiments/af_endpoint_clinical_validity/tests experiments/af_density_estimand_validity_audit/tests
$PYTHON experiments/af_endpoint_clinical_validity/scripts/construct.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/associations.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/cohort_changes.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/within_support.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/prediction.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/future_perturbation.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/confirmation_clock.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/verify.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/figure.py
$PYTHON experiments/af_endpoint_clinical_validity/scripts/reviewer_packets.py
```

`reviewer_packets.py` writes private files and a blank reviewer form. Do not rerun it after a clinician has begun reviewing without first preserving the clinician's completed form. The initial execution was interrupted to correct shared-axis plotting before the finalized packet was regenerated. A first standalone prediction invocation failed due to a missing import path; it was corrected and the clean-interpreter import is now tested. These attempts did not produce numerical results. No silent fallback or clinical adjudication was used.

The accelerated Cox estimator was independently checked against lifelines point estimates for all six matched models; maximum absolute HR difference 3.9e-7. Reference immediate endpoint time and status matched 734 original eligible episodes. Tests exercise selected edge conditions and do not establish signal-label validity. Initial protocol and results were reviewed after execution; the lack of clinical adjudication and post-inspection exploratory design prevent confirmatory interpretation.
