# Four-Cohort AF Termination Survival Benchmark (Zenodo Extension) — Master Report

## 1. Executive Summary
Extending the locked 3-cohort Holter benchmark (`IRIDIA`, `LTAFDB`, `SHDB`; `n = 618` episodes, `201` patients) to external multi-day ambulatory wearable ECG (`ZENODO` v6 `10.5281/zenodo.23921320`, confirmed `0 = non-AF, 1 = AF` polarity; strict `gap = 10 s`: `n = 116` episodes, `16` patients, `84` 60-min terminations, `101` density-defined episodes across `11` patients) yields a unified four-cohort benchmark of **`n = 734` strict episodes (`217` patients, `553` density-defined across `117` patients)** (`n = 793` under relaxed `<=5%` Zenodo missingness). Note: `ZENODO` underwent prior aggregate viability/outcome auditing (`78ed86f6`) and is accurately described as **held out from model development**, not outcome-blinded.

Key verified findings:
1. **100% Baseline & Holter Parity:** Exact reproduction of prior 3-cohort counts, Cox HRs (`0.9539`, `0.9463`, `1.0822`, `1.0391`), frozen `M17_LogisticHazard` OOF LOCO metrics (`A3=0.6549`, `A5=0.7137`, `A6=0.7138`), and `618/618` beat-harmonized Holter episodes.
2. **External Personalization Transfer (Tier 1B Primary):** Without retraining or hyperparameter tuning, 3-cohort frozen `M17_LogisticHazard` transferred `A5_ConvHistory_Pers` to strict `ZENODO` at AUROC **0.774** (95% CI 0.646–0.970, Brier 0.1533) vs `A3_ConvHistory` **0.739** (ΔAUROC **0.036**, 95% CI -0.035–0.140, `p_boot = 0.7865`). `M23_SurvivalPFN` achieved `A5` AUROC **0.806** vs `A3` **0.720** (ΔAUROC **0.086**).
3. **Lack of Incremental Value from AF Density:** Adding `w6h_density` beyond `A5` yielded ΔAUROC **-0.030** (95% CI -0.093–0.022) on strict `ZENODO` for `M17`, and **-0.017** (95% CI -0.041–0.002) in 4-cohort LOCO.
4. **4-Cohort Pooled Associations & Heterogeneity:** Across all `553` strict density-defined episodes, burden-adjusted Cox (`S2`) gave HR **0.939** (`95% CI` 0.892–0.987, `p = 0.0139`), attenuating to HR **1.022** (`p = 0.5137`) after conventional-history adjustment (`S3`).

## 2. Four-Cohort Inventory
```
cohort  n_recordings  n_patients_total  total_monitoring_hours  known_rhythm_hours  af_rhythm_hours  n_raw_af_intervals  n_landmark_6m_episodes  n_landmark_6m_patients  n_defined_6h_density_episodes  n_defined_6h_density_patients  n_events_60m  n_terminated_followup  n_censored_before_60m  n_gt5_prior_resolved
IRIDIA           167               152             6690.475926         6687.050926      1608.491631                 388                     226                     121                             80                             37            59                    184                      6                     3
LTAFDB            84                84             1960.600000         1934.923342      1033.014883                3286                     255                      37                            254                             36           193                    238                      6                   129
  SHDB            98                93             2330.710278         2330.492607       455.973975                 751                     137                      43                            118                             33            95                    137                      0                    35
ZENODO            39                39             6403.928889         6283.618479       711.754056                1954                     116                      16                            101                             11            84                    109                      4                    63
```

## 3. Verification Status
`verification_results.csv`: 25/25 automated tests passed.
