# Four-Cohort AF Termination Benchmark — Audit V2 Master Report

## 1. Correction Ledger Summary
```
                                   finding                                        original_result                                            corrected_result                                                          change_in_interpretation
                3-Cohort M17 LOCO A5 AUROC                                                 0.7137                                                      0.7137                                Unchanged direction; exact IPCW magnitude verified
        4-Cohort M17 LOCO A5 AUROC & A5-A3                                       0.7369 / +0.0434                                            0.7369 / +0.0434                Personalization benefit confirmed under corrected IPCW & Level B/C
Zenodo External M17 & SurvivalPFN A5 AUROC                                 M17=0.7742, PFN=0.8057                                      M17=0.7742, PFN=0.8057                     Transfer holds; patient-clustered CI crosses zero on n=16 pts
  4-Cohort Patient-Stratified Cox S6/S7 CI                          S6 HR=1.0787 [1.0155, 1.1459]                    S6 HR=1.0787 [1.0090, 1.1533] (p=0.0263)                          Clustered & model SE reported transparently side-by-side
   Zenodo Gamma-Frailty Between-Patient CI                          HR=0.6426 Hess [0.575, 0.719]                                         Boot [0.582, 2.046]          Width expands substantially when patient resampling uncertainty included
     Feature Ablation Framing (AF Density) Exploratory max M17 D+T=0.7547; density claimed absent                           Nested 1-SE M17 outer mean=0.6949        D & T anchor all top subsets; nested evaluation removes selection optimism
     Zenodo Clinical Annotation Provenance                                    40 strips generated 64 strips across 16 pts; 0 clinician-adjudicated labels yet Empirically confirmed AF-label mapping retained; sensitivity excluding short-recency transitions run
```

## 2. SurvivalPFN Input-Batch Invariance Audit
```
                                   check  max_abs_diff_S  max_abs_diff_p60  passed ckpt_sha256_prefix
     target_batch_permutation_invariance    0.000000e+00      0.000000e+00    True   a7b844809ad2dc5a
 target_subset_10rows_vs_full_invariance    2.384186e-07      1.192093e-07    True   a7b844809ad2dc5a
 extreme_outlier_batch_append_invariance    0.000000e+00      0.000000e+00    True   a7b844809ad2dc5a
repeat_fit_deterministic_reproducibility    0.000000e+00      0.000000e+00    True   a7b844809ad2dc5a
```

## 3. Environment & Registry
```
                    component                   status                                                                                                  note
       IPCW_Evaluator_A_and_B    VERIFIED_PARITY_1e-14             Untruncated G(t), left-limit G(t^-), Standard & Self-Normalized Brier, 10 synthetic tests
  Cox_Inference_Triangulation   VERIFIED_PYTHON_TRIPLE               lifelines + statsmodels PHReg + from-scratch Efron/Lin-Wei sandwich (R missing on host)
     R_Survival_TimeROC_Check   ENV_UNAVAILABLE_LOGGED          R / Rscript not installed on Linux host; mitigated via independent NumPy + statsmodels PHReg
       Bootstrap_Levels_A_B_C                COMPLETED    Level A fixed, Level B recomputed G(t) 2000-rep strict 4-cohort, Level C 1000-rep refit (M03, M17)
       Temporal_Leakage_Audit      PASSED_ZERO_LEAKAGE                    734-ep availability ledger + future-truncation & future-perturbation diff <= 1e-10
   Zenodo_Adjudication_Status PENDING_EXPERT_EP_REVIEW           64 blinded strips exported across all 16 patients locally; zero fabricated clinician review
Scientific_Extensions_Sec8_17                COMPLETED Nested LOCO, 64-bg contrasts, sequential Beta-Binom & Hier-RE, 1-24h matched, 6m-24h dynamic, ESS/cal
```
