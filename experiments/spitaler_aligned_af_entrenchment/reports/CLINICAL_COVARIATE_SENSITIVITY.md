# SHDB-AF Clinical Metadata Adjustment Sensitivity

Recovered `f8_age`, `f8_sex`, `f8_lad_mm`, and `f8_lvef_pct` strictly within SHDB-AF (`137/137` episodes complete across `43` unique patients / `46` records) with zero cross-cohort imputation. Unmeasured clinical variables (antiarrhythmic medications, prior ablation/cardioversion, heart failure, comorbidities) remain residual limitations.

```
         population                              model  n_episodes  n_patients  n_events target_term       hr    ci_lo    ci_hi        p  hr_lad10  p_lad10
SHDB_DensityDefined          SHDB_Density_Burden_Unadj         118          33       118         d10 0.938145 0.853694 1.030951 0.184617       NaN      NaN
SHDB_DensityDefined       SHDB_Density_Burden_Plus_LAD         118          33       118         d10 0.937380 0.858365 1.023670 0.150065  1.143365 0.450351
SHDB_DensityDefined    SHDB_Density_Burden_Plus_AgeSex         118          33       118         d10 0.935304 0.863046 1.013611 0.103007       NaN      NaN
SHDB_DensityDefined SHDB_Density_Burden_Plus_FullClin4         118          33       118         d10 0.933948 0.867992 1.004917 0.067438  1.156809 0.410335
 SHDB_CompletePrior                  SHDB_ExpRec_Unadj         120          35       120      L_star 0.895164 0.798627 1.003370 0.057144       NaN      NaN
 SHDB_CompletePrior                  SHDB_ExpRec_Unadj         120          35       120      R_star 0.950639 0.841934 1.073379 0.413897       NaN      NaN
 SHDB_CompletePrior                  SHDB_ExpRec_Unadj         120          35       120         LxR 1.003268 0.956654 1.052154 0.893075       NaN      NaN
 SHDB_CompletePrior         SHDB_ExpRec_Plus_FullClin4         120          35       120      L_star 0.882384 0.786162 0.990383 0.033667  1.126603 0.449669
 SHDB_CompletePrior         SHDB_ExpRec_Plus_FullClin4         120          35       120      R_star 0.954181 0.841427 1.082046 0.464779  1.126603 0.449669
 SHDB_CompletePrior         SHDB_ExpRec_Plus_FullClin4         120          35       120         LxR 1.008939 0.959610 1.060804 0.727867  1.126603 0.449669
```
