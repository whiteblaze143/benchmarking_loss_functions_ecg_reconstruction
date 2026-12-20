# Reproducibility manifest — interim

This is an in-progress aggregate audit. Existing source analyses and the locked reference population were not overwritten. Participant-level timelines, predictions, waveform packets and simulation draws stay in the local private data directory. This document does not claim a complete dependency lock or complete source-data provenance.

- Audit checkout: `feat/af-density-rigorous-audit-v2`, base commit `4b58ffc7a9a7b67a0a9cb1c9635d3582e492b572`. Audit scripts and outputs are currently uncommitted; the base commit alone does not reproduce them. The accompanying checksum file captures the audited snapshot.
- Canonical manifest: `/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet`; SHA-256 `e50265d595c14a6a1659bc68c6e7bba6f85b825e4fef3e964d742535955c5469`.
- Separate canonical timeline: `/data/mithunmanivannan/datasets/zenodo_23921320/final_clinical_inference_local/canonical_timelines.parquet`; SHA-256 `241efa0c0914393160f791b0328c9216f28d4e6bcb4c7aaaf4c29d912ea6703f`. This is a derived private input, not a checksum of every original source recording.
- Private working outputs: `outputs/audit_v2` resolves under `/data/mithunmanivannan/datasets/zenodo_23921320/rigorous_audit_v2_local`.
- Python 3.12.3; NumPy 2.3.5; pandas 2.3.3; SciPy 1.16.3; lifelines 0.30.3; scikit-learn 1.8.0. This abbreviated environment inventory is not a lockfile.
- New simulation and patient bootstrap analyses use seed 20261219 unless the relevant source script or report states otherwise. Simulation uses 1,000 repetitions per scenario; full prediction refit uses 1,000; piecewise Cox and parametric AFT use 200 each. Fixed-prediction bootstraps and inherited analyses have their own documented settings.
- Scripts, exact commands where recorded, endpoint definitions, iteration counts and failures are linked in the individual reports. Do not infer that an absent recorded failure proves that warnings were monitored in historical scripts.

From this checkout, with the virtual environment above, the matched-patient sensitivity is:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/patient_matched_cox.py
```

The matched parametric comparison is:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/aft_comparison.py /home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet experiments/af_temporal_statistical_validity_audit --bootstrap 200
```

`AUDIT_OUTPUT_SHA256.txt` records public aggregate scripts and results at the time it was last generated. Input hashes and output hashes establish identity, not correctness, clinical validity, or that raw source inputs have been completely inventoried. Further work must extend the environment and source-data inventory and update hashes after edits.
