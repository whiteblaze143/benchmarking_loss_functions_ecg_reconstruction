# AF density real-data audit

This isolated audit uses the released IRIDIA-AF rhythm labels and the locally available SHDB-AF and LTAFDB annotations. Patient-level results are written under `outputs/audit_v2`, which is linked to private local storage. The originally supplied code and its SHA-256 manifest are preserved in `outputs/audit_v2/supplied_snapshot`.

The raw-annotation baseline is a different analysis from the earlier beat-harmonized benchmark: it uses actual per-file calibration exclusions, requires observed onset and known lookback, and does not apply the benchmark's beat-level harmonization. A separate replay on the benchmark's canonical timelines reproduces all 618 original episodes and the cluster-robust Cox estimates. The differences and source checks are recorded in `outputs/audit_v2/00_repo_forensic_report.md`.

The audit checks censoring at the horizon, patient-clustered uncertainty, known historical rhythm, confirmed sustained termination, and past-only history. Predictions are evaluated on held-out cohorts; bootstrap intervals resample patients and recompute censoring weights while holding the fitted predictions fixed. `G=(1-B)D` uses the stated convention `G=0` at zero burden, but is not continuous there. The clinician's blinded endpoint review remains pending; these retrospective analyses do not establish clinical endpoint validity.

Run the tests with `PYTHONPATH=experiments/af_density_rigorous_audit_v2 python -m pytest -q experiments/af_density_rigorous_audit_v2/tests`. The full run and its parameters are recorded in `outputs/audit_v2/full_run.log` and `run_real_data_audit.py`; all reported results must be checked against completed output files.
