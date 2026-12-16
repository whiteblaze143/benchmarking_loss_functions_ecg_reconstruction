# Spitaler-Aligned Duration-Dependence Replication

Endpoint is strictly defined as **annotated AF-to-non-AF transition** (not confirmed spontaneous sinus rhythm). Primary populations apply 6-minute left truncation (`entry = 360s`); all known-onset runs (`entry = 0s`) and Zenodo-excluded (`3Cohort`) cohorts are reported alongside.

## 1. Survival Models & Shape Parameter $k$ (Spitaler Reference $k = 0.767$)
```
                            population                      model  n_episodes  n_patients  n_events  shape_k  shape_k_boot_lo  shape_k_boot_hi  theta_frailty  theta_boot_lo  theta_boot_hi           aic  converged
               4Cohort_Landmark6m_n734                Exponential         734         217       668 1.000000              NaN              NaN       0.000000            NaN            NaN   2617.998976       True
               4Cohort_Landmark6m_n734                    Weibull         734         217       668 0.200459         0.150202         0.303111       0.000000            NaN            NaN   1781.473048       True
               4Cohort_Landmark6m_n734      Weibull_SharedFrailty         734         217       668 0.558829         0.442954         0.679564       0.951732       0.640472       1.368429   1574.924205       True
               4Cohort_Landmark6m_n734                  LogNormal         734         217       668      NaN              NaN              NaN       0.000000            NaN            NaN   1785.963854       True
               4Cohort_Landmark6m_n734 Flexible_3df_PoissonSpline         734         217       668      NaN              NaN              NaN            NaN            NaN            NaN   1784.636371       True
      3Cohort_NoZenodo_Landmark6m_n618                Exponential         618         201       559 1.000000              NaN              NaN       0.000000            NaN            NaN   2258.250356       True
      3Cohort_NoZenodo_Landmark6m_n618                    Weibull         618         201       559 0.212145         0.148081         0.331222       0.000000            NaN            NaN   1586.256849       True
      3Cohort_NoZenodo_Landmark6m_n618      Weibull_SharedFrailty         618         201       559 0.552230         0.426226         0.697043       0.882684       0.637822       1.250480   1422.909784       True
      3Cohort_NoZenodo_Landmark6m_n618                  LogNormal         618         201       559      NaN              NaN              NaN       0.000000            NaN            NaN   1591.016241       True
      3Cohort_NoZenodo_Landmark6m_n618 Flexible_3df_PoissonSpline         618         201       559      NaN              NaN              NaN            NaN            NaN            NaN   1590.057545       True
         4Cohort_AllKnownOnset_Entry0s                Exponential        5392         306      5278 1.000000              NaN              NaN       0.000000            NaN            NaN   2675.853624       True
         4Cohort_AllKnownOnset_Entry0s                    Weibull        5392         306      5278 0.373654         0.350719         0.396478       0.000000            NaN            NaN -17967.449117       True
         4Cohort_AllKnownOnset_Entry0s      Weibull_SharedFrailty        5392         306      5278 0.579668         0.526236         0.613661       2.012296       1.610619       2.298472 -21767.582921       True
         4Cohort_AllKnownOnset_Entry0s                  LogNormal        5392         306      5278      NaN              NaN              NaN       0.000000            NaN            NaN -20301.993069       True
         4Cohort_AllKnownOnset_Entry0s Flexible_3df_PoissonSpline        5392         306      5278      NaN              NaN              NaN            NaN            NaN            NaN -19261.739646       True
3Cohort_NoZenodo_AllKnownOnset_Entry0s                Exponential        4337         268      4266 1.000000              NaN              NaN       0.000000            NaN            NaN   2803.905782       True
3Cohort_NoZenodo_AllKnownOnset_Entry0s                    Weibull        4337         268      4266 0.368664         0.346128         0.390831       0.000000            NaN            NaN -14237.906508       True
3Cohort_NoZenodo_AllKnownOnset_Entry0s      Weibull_SharedFrailty        4337         268      4266 0.583679         0.541176         0.622253       1.990738       1.550175       2.422581 -17502.328992       True
3Cohort_NoZenodo_AllKnownOnset_Entry0s                  LogNormal        4337         268      4266      NaN              NaN              NaN       0.000000            NaN            NaN -16131.996105       True
3Cohort_NoZenodo_AllKnownOnset_Entry0s Flexible_3df_PoissonSpline        4337         268      4266      NaN              NaN              NaN            NaN            NaN            NaN -15289.405476       True
```

## 2. Conditional 1h Termination Probabilities Across Supported Landmarks
Landmarks with `< 20` at-risk episodes, `< 10` patients, `< 5` events, or horizon exceeding observation (e.g., 24h) are flagged rather than extrapolated.
```
 landmark_min  n_at_risk  n_patients_at_risk  n_events_next_1h      support_flag_1h              support_flag_24h  km_cond_term_1h  weibull_cond_term_1h  frailty_weibull_cond_term_1h  lognormal_cond_term_1h
            6        734                 217               431            SUPPORTED                     SUPPORTED         0.593728              0.627312                      0.409472                0.633192
           15        503                 205               227            SUPPORTED                     SUPPORTED         0.455639              0.518904                      0.340740                0.525171
           30        394                 197               144            SUPPORTED                     SUPPORTED         0.371482              0.419579                      0.276044                0.423635
           60        295                 174                82            SUPPORTED                     SUPPORTED         0.281659              0.314922                      0.206601                0.315209
          120        206                 142                57            SUPPORTED                     SUPPORTED         0.280820              0.218757                      0.141710                0.215194
          240        107                  87                11            SUPPORTED                     SUPPORTED         0.102901              0.142092                      0.089437                0.136024
         1440          8                   8                 1 INSUFFICIENT_SUPPORT UNSUPPORTED_HORIZON_OR_SAMPLE              NaN                   NaN                           NaN                     NaN
```
