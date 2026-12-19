# Research Limitations, Null Findings & Blocked Dependencies

1. **Blocked / Uninstalled Packages (Zero Substitution):**
```
                                             component                          library                status device
M09_RandomSurvivalForest / M11_GradientBoostedSurvival         scikit-survival (sksurv) BLOCKED_NOT_INSTALLED    NaN
                                 M15_CatBoost_Survival                         catboost BLOCKED_NOT_INSTALLED    NaN
                   M18_M22_AutonSurvival_TabPFN_TabICL auton_survival / tabpfn / tabicl BLOCKED_NOT_INSTALLED    NaN
```
2. **Sample Size & Effective Patient Count in Zenodo:** Strict `gap=10s` yields `n=116` episodes from `16` patients (`101` density-defined from `11` patients), yielding wide patient-clustered CIs.
3. **Clinical covariates and rhythm subtypes:** Zenodo AF polarity is confirmed (`AF_annotation`: `0 = non-AF`, `1 = AF`). The dataset does not provide separate AFL/AT labels or EHR medication and ablation covariates.
4. **Statistical Null Findings:** AF density (`A6 - A5` and `A4 - A3`) does not consistently improve 60-min termination prediction beyond conventional history or prior termination history.
