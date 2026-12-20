# ADEMP simulation — initial Cox scenarios

Status: partial. This experiment checks the patient-clustered Cox estimator under three controlled mechanisms. It does not simulate AF timelines, density construction, prediction pipelines or the full requested scenario grid.

## Aims and data generation

The aim was to assess estimation and 95% interval coverage when the density coefficient is known, and to examine a null scenario in which a shared patient variable affects both event and censoring hazards. Each replicate contains 80 patients with four episodes each. A normally distributed synthetic exposure and independent normal burden enter an exponential event hazard with coefficients beta and 0.35. Censoring is exponential. In the shared-frailty scenario, a patient-level normal variable adds 0.7 times its value to log event hazard and 0.8 times its value to log censoring hazard. The exposure is independent of frailty, so its true null association remains zero. These variables are synthetic and do not reproduce the bounded or structurally undefined Charitos density.

The estimand is the log hazard ratio per one synthetic exposure unit, conditional on burden and, for the frailty mechanism, the data-generating patient effect. For a nonzero exposure effect, a marginal Cox estimand in a frailty population need not equal that conditional coefficient. The only frailty scenario here uses a zero coefficient and independent exposure. The fitted model includes exposure and burden but not the latent frailty, and uses patient-clustered sandwich standard errors. Each scenario used 1,000 independent repetitions with seed 20261219.

## Results

| Scenario | True coefficient | Mean estimate | 95% interval coverage | Coverage MCSE | Rejection of zero | Rejection MCSE | Valid / attempted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Null, independent censoring | 0 | −0.0002 | 0.944 | 0.0073 | 0.056 | 0.0073 | 1000 / 1000 |
| Positive effect, independent censoring | 0.35 | 0.3547 | 0.946 | 0.0071 | 1.000 | See below | 1000 / 1000 |
| Null, shared frailty and informative censoring | 0 | −0.0018 | 0.939 | 0.0076 | 0.061 | 0.0076 | 1000 / 1000 |

The reported MCSEs use the binomial plug-in formula. For the observed 100% rejection in the positive scenario that formula returns zero, but the true power is not known exactly: with 1,000 successes, a rough one-sided 95% upper bound for the missed-rejection probability is 0.003. There were no recorded failed fits. Warnings were promoted to failures. The detailed draws and run log remain in the private `outputs/audit_v2/simulation_cox` directory; only aggregate outputs are copied here.

These results check estimator behavior under the specified mechanisms and do not validate the clinical analysis. In particular, the null shared-frailty scenario does not test censoring driven directly by density, a nonzero effect under frailty, unknown onset, measurement error, interval fragmentation, nonlinear or time-varying effects, treatment, or the discrimination and calibration of prediction models. The larger requested ADEMP simulation remains incomplete.

## Reproducibility

`simulate_cox_coverage.py` contains the data-generating distributions and fitting code. Run from the rigorous-audit checkout with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/simulate_cox_coverage.py OUTPUT_DIRECTORY --replicates 1000 --seed 20261219`. The aggregate is `SIMULATION_COX_SUMMARY.csv` and the failure ledger is `SIMULATION_COX_FAILURES.csv`.
