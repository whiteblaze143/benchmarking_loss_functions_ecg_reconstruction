# Ambulatory AF termination benchmark

The runner imports the original ambulatory cohort builder and evaluation helpers. It uses SurvivalPFN 0.1.0 from PyPI with the frozen v0.1 checkpoint at Hugging Face revision a4ccf9950c73723ca20296f624e649f344e2165a. The expected SHA-256 is a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb.

Use an isolated environment with the published package, PyArrow and statsmodels. Pass the verified checkpoint with `--checkpoint`, the CUDA or CPU device with `--device`, and an output directory with `--out`. Use `--core` for the first comparison of conventional history with and without density. The default run extends this to prespecified feature sets and two parametric AFT baselines. Both modes run the inherited patient-grouped splits and all three held-out cohorts.

The one-hour intervals use a paired patient bootstrap within each cohort and condition on the fitted predictions and IPCW weights. The population requiring a fully observed previous episode is evaluated separately, including its own conventional-history baseline. Survival probabilities use seconds and refer to annotation-defined AF termination.

## Benchmark entry points

Use `environment.yml` to install the published packages and `config.yaml` to record the checkpoint, evaluation horizons, and random seeds. Verify the checkpoint checksum before inference. The runners use the frozen ambulatory feature ledger through the original cohort builder.

| Work | Entry point |
|---|---|
| Frozen model smoke check, cohort preparation, split manifests, Cox and SurvivalPFN runs | `run_matched.py` |
| Nested spline, elastic-net, tree and neural baselines | `run_tree_baselines.py` and its `--neural` mode |
| Duration and time-varying Cox comparisons | `run_duration_heuristics.py`, `run_piecewise_cox.py` |
| Context, endpoint and history sensitivity | `run_matched.py --core` with its sensitivity options, followed by `score_context_draws.py` for replay of saved contexts |
| Individual curves and evaluation | `score_survival_curves.py`, `export_pfn_distributions.py`, `score_pooled.py`, `score_calibration.py` |
| Combined tables, confidence intervals and prediction identity audit | `assemble_benchmark.py`, `bootstrap_benchmark.py`, `verify_benchmark_predictions.py` |
| Figures and observed support | `plot_expanded_benchmark.py`, `plot_calibration_horizons.py`, `plot_context_sensitivity.py`, `plot_persistence_sensitivity.py`, `describe_density_burden.py` |
| Existing MIMIC pilot endpoint and feature support | `prepare_mimic_pilot.py` |

The completed run artifacts, package locks, checksums, and launch logs are under `/data/mithunmanivannan/codex_artifacts/af_survivalpfn`. The scientific report is in `reports/SURVIVALPFN_AF_TERMINATION_REPORT.md`.
