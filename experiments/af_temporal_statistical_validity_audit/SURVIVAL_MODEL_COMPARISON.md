# Matched survival-model comparison

The exploratory fits use the same 452 density-defined episodes from 106 patients, including 428 annotated terminations, at the locked six-minute landmark. They adjust for six-hour AF burden. An increase in density of 0.10 is the exposure contrast. The accelerated failure time (AFT) models describe the ratio of remaining time to termination, conditional on covariates and the selected parametric distribution; the Cox model describes a conditional hazard ratio. They are distinct quantities, and the confidence intervals come from different procedures.

| Model | Density effect | 95% interval | Full-likelihood AIC |
| --- | ---: | ---: | ---: |
| Cox, cohort-stratified | HR 0.946 | 0.899–0.996 | Not comparable |
| Weibull AFT | Time ratio 1.109 | 1.003–1.216 | 4153.96 |
| Log-normal AFT | Time ratio 1.098 | 0.967–1.221 | 4126.05 |
| Log-logistic AFT | Time ratio 1.109 | 0.971–1.263 | 4125.09 |

The AFT point estimates suggest longer remaining times at higher density for a given burden and cohort, under the model assumptions. Their intervals are patient-level percentile bootstrap intervals from 200 resamples within cohort. All 200 fits succeeded for each AFT model; a failure ledger is in `AFT_BOOTSTRAP_FAILURES.csv`. With only 200 samples the interval endpoints are imprecise. The Cox interval uses a patient-cluster sandwich estimator. These results are exploratory, and the three AFT intervals do not establish a common effect independent of modelling assumptions.

All models use the same endpoint and cases, but their cohort adjustment differs: Cox has a separate unspecified baseline hazard for each cohort; the AFT fits use cohort indicators and a common distributional shape. Each uses a ridge penalty of 1e-6. The AFT AIC values use full likelihood on the same time scale and are comparable to each other within this analysis. The Cox partial-likelihood AIC must not be compared directly with them. An AIC difference alone does not demonstrate superior out-of-sample calibration or clinical validity. No common absolute-risk prediction or held-out calibration comparison was done here.

Exact estimates, counts and seeds are in `SURVIVAL_MODEL_COMPARISON.csv`; `aft_comparison.py` is the fitting code. All conclusions remain subject to selection, censoring, patient dependence and endpoint limitations in `ASSUMPTION_FAILURE_REGISTER.md`.
