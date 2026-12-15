# AF Episode Termination Prediction — Comprehensive Survival Modeling and Personalized Prognostic Validation (`AF_TERMINATION_SURVIVAL_MASTER_REPORT.md`)

- **Git Commit (Base):** `9d46f6156d616393abbd6565db1dad9ccc50f665`
- **Environment:** Python `3.12.3` (`torch 2.6.0+cu124`, NVIDIA A100-PCIE-40GB; SurvivalPFN isolated env `survivalpfn_v0.1.pt` `sha256[:16]=a7b844809ad2dc5a`).
- **Scientific Framing:** Personalized prediction of AF episode termination using longitudinal episode history, evaluating Charitos AF density as a candidate additional biomarker.
- **Estimand Separation:** Association models (`S01`–`S08`) estimate relative termination hazard / time ratios over **full observed post-landmark follow-up** (`n = 452` density-defined episodes, `106` patients). Predictive benchmarks estimate **60-minute post-landmark termination probability** (`n = 618` landmark episodes, `201` patients) using IPCW AUROC, IPCW Brier, and logistic calibration.
- **Preservation & Integrity:** Prior frozen directories remain untouched. Blocked packages (`sksurv`, `catboost`, `auton_survival`, `tabpfn`, `tabicl`) are logged explicitly as `BLOCKED` in `results/model_failure_registry.csv` without substitution.

---

## 1. Executive Scientific Verdict (Eight Explicit Verdicts)

| Scientific Question / Claim | Verdict | Supporting Evidence |
| --- | --- | --- |
| **1. AF density as a population-level prognostic marker** | **CONDITIONAL** | Full follow-up burden-adjusted Cox (`S01`): `HR = 0.946` (`95% CI [0.899, 0.996]`, `p = 0.0347`); Mundlak between-patient (`S02`): `HR = 0.844` (`p = 0.00017`). Attenuates after conventional episode-history adjustment (`S01`: `HR = 1.039`, `p = 0.313`; `S02` between: `HR = 0.905`, `p = 0.0545`). |
| **2. AF density as a within-patient dynamic marker** | **NOT SUPPORTED** | Full-cohort retrospective within-patient `HR = 1.076` (`p = 0.0137`; conv-hist adj `HR = 1.151`), but vanishes when LTAFDB is excluded (`HR = 0.999`, `p = 0.958`) and crosses null under strictly prospective past-only references (`HR = 1.075`, `p = 0.0684`). |
| **3. AF density beyond AF burden** | **PASS (association) / MODEL-DEPENDENT (prediction)** | Significant in burden-adjusted Cox (`p = 0.0347`) and improves linear/discrete models (`M01`, `M03`) in `A2` vs `A1`, but degrades `M14_LightGBM_Discrete` (`0.5981 -> 0.5869`) and `M23_SurvivalPFN` (`0.6210 -> 0.5834`). |
| **4. AF density beyond conventional episode history** | **NOT SUPPORTED** | Attenuates completely in Cox (`HR = 1.039`, `p = 0.313`) and yields negative or null LOCO macro AUROC deltas in `A4` vs `A3` across `M01` (`0.6697 -> 0.6530`), `M03` (`0.6763 -> 0.6588`), `M14` (`0.6983 -> 0.6756`), `M17_LogisticHazard` (`delta = -0.0364`, `95% CI [-0.0642, -0.0096]`), and `M23_SurvivalPFN` (`delta = -0.0051`, `95% CI [-0.0162, +0.0067]`). |
| **5. AF density beyond personalized termination history** | **NOT SUPPORTED** | `A6` vs `A5` shows no consistent gain across `M01` (`0.6754 -> 0.6621`), `M03` (`0.6889 -> 0.6676`), `M14` (`0.6958 -> 0.6857`), `M17_LogisticHazard` (`delta = +0.0002`, `95% CI [-0.0178, +0.0184]`), or `M23_SurvivalPFN` (`delta = +0.0033`, `95% CI [-0.0046, +0.0113]`). |
| **6. Clinical value of patient-specific adaptation** | **PROMISING / MODEL-DEPENDENT** | Incorporating prior resolved termination outcomes (`A5` vs `A3`) improves LOCO macro AUROC and Brier in `M17_LogisticHazard` (`0.6549 -> 0.7137`, `delta = +0.0587`, `95% CI [+0.0182, +0.0942]`, Brier `0.2084 -> 0.1928`), `M23_SurvivalPFN` (`0.6993 -> 0.7205`, `delta = +0.0212`, `95% CI [-0.0120, +0.0499]`), `M04_Cloglog` (`0.6776 -> 0.6905`), and `M03_DiscreteLogit` (`0.6763 -> 0.6889`), subject to cross-cohort calibration drift. |
| **7. Incremental value of SurvivalPFN** | **NOT ESTABLISHED** | `M23_SurvivalPFN` on `A5` (`0.7205` LOCO macro AUROC, Brier `0.1993`) does not significantly differ from `M17_LogisticHazard` (`0.7137`, Brier `0.1928`; head-to-head `delta AUROC = +0.0069`, `95% CI [-0.0198, +0.0388]`; `Patient_5Fold` AUROC `M17 = 0.7187` vs `M23 = 0.7045`). Crucially, `SurvivalPFN` replicates the same null AF-density finding. |
| **8. Incremental value of ECG-derived physiological features** | **INCONCLUSIVE / NOT SUPPORTED** | Adding ventricular ECG features (`A8` vs `A5`) aids `M02_ElasticNet_Cox` (`0.7101 -> 0.7220`) and `M16_DeepSurv` (`0.6934 -> 0.7173`), but reduces `M14_LightGBM` (`0.6958 -> 0.6729`), `M17_LogisticHazard` (`0.7137 -> 0.7067`), and `M23_SurvivalPFN` (`0.7205 -> 0.6961`). |

---

## 2. Background & Study Rationale
Whether the temporal concentration of atrial fibrillation (AF) episodes—quantified via continuous-time Charitos AF density—captures intrinsic atrial persistence beyond cumulative AF burden and conventional episode history remains unsettled. Prior analyses in IRIDIA-AF, SHDB-AF, and LTAFDB found opposing between-patient and within-patient hazard associations alongside mixed predictive value. We reposition the central question around whether **longitudinal patient episode history** enables personalized AF episode termination prediction, evaluating AF density rigorously as a candidate additional biomarker under a leakage-audited multi-cohort survival benchmark.

---

## 3. Data Provenance & Cohort Reconciliation (`results/cohort_inventory.csv`)
Across `349` ambulatory ECG recordings from `329` globally unique patients (`10,981.79` total monitoring hours; `10,952.47` known-rhythm hours), `8,540` raw AF intervals harmonize into `4,425` `runs_g0` runs (`618` 6-minute landmark episodes across `201` unique patients; `452` 6-hour density-defined episodes across `106` unique patients). Patient identifiers are verified globally unique across cohorts, and chronological history grouping uses `(cohort, patient, record)` so cross-cohort record ID collisions (e.g., `record == "113"`) cannot mix episodes.

```
cohort  n_recordings  n_patients  total_monitoring_hours  known_rhythm_hours  n_raw_af_intervals  n_harmonized_runs_g0  n_landmark_6m_episodes  n_landmark_6m_patients  n_defined_6h_density_episodes  n_defined_6h_density_patients
IRIDIA           167         152             6690.475994         6687.050972                 388                   388                     226                     121                             80                             37
LTAFDB            84          84             1960.600000         1934.923342                7358                  3286                     255                      37                            254                             36
  SHDB            98          93             2330.710278         2330.492607                 794                   751                     137                      43                            118                             33
 TOTAL           349         329            10981.786272        10952.466921                8540                  4425                     618                     201                            452                            106
```

### Inclusion Flow (`results/episode_inclusion_flow.csv`)
```
                           stage  n_episodes  n_patients                                             note
              1_Raw_AF_Intervals        8540         307                        Raw annotated AF segments
            2_Harmonized_Runs_g0        4425         307                Zero-gap merged canonical AF runs
3_KnownOnset_Survive_6m_Landmark         618         201 Known onset + complete 6h pre-onset + dur > 360s
            4_Defined_6h_Density         452         106                        Strict 0 < w6h_burden < 1
```

---

## 4. Landmark Design, Endpoints, Discrete-Time Boundary Audit & Zero-Lookahead Verification
- **Two Explicit Estimands:**
  1. **Cox/AFT Association Estimand (`n = 452`, `106` patients):** Relative instantaneous termination hazard (Cox) or survival time ratio (AFT) across the **full observed post-landmark follow-up** (`remaining_sec`, `terminated`).
  2. **60-Minute Predictive Estimand (`n = 618`, `201` patients):** Predicted cumulative probability `P(T <= 3,600 s | survived 360 s landmark)` evaluated at `H = 3,600 s` via IPCW AUROC and IPCW Brier score.
- **Discrete-Time Interval Boundary Fix:** `build_person_period` in `scripts/03_predictive_benchmark.py` uses exact `(b0, b1]` bin assignment (bin 0 covering `[0, b1]`) for all 12 five-minute bins (`300 s` through `3,600 s`), ensuring events occurring exactly on bin boundaries (`300, 600, ..., 3600 s`) are properly labeled without early loop termination. Empirical check confirmed 0 exact `1e-6` boundary hits on the real 618-episode manifest, and unit tests verify exact `(b0, b1]` handling at every boundary.
- **Automated Verification (`tests/test_leakage_and_endpoints.py`):** 6 unit/integration tests verify discrete-time boundaries, direct `F0`–`F3` recomputation invariance under post-onset mutations, `F4`–`F5` bit-identity including unresolved-60m-window boundary exclusion, censoring at monitoring ends and zero unknown-rhythm termination transitions, global `(cohort, patient, record)` separation, and calibration/bootstrap artifact integrity.

---

## 5. Feature Blocks & Density Eligibility (`results/density_eligibility.csv`, `feature_availability.csv`)
```
density_eligibility_category  n_episodes  n_patients  mean_w6h_burden  mean_w6h_density
    Defined_Density_MultiRun         387          80         0.667250          0.671106
   Defined_Density_SingleRun          65          50         0.337281          1.000000
            No_Historical_AF         166         128         0.000000               NaN
```

```
block                         feature  n_available  n_total  pct_available
   F0                  f0_elapsed_sec          618      618     100.000000
   F0               f0_avail_hist_sec          618      618     100.000000
   F0                f0_hist_coverage          618      618     100.000000
   F1                      w6h_burden          618      618     100.000000
   F2                     w6h_density          452      618      73.139159
   F2                w6h_density_fill          618      618     100.000000
   F3                    w6h_log_runs          618      618     100.000000
   F3                 w6h_log_recency          618      618     100.000000
   F3          w6h_longest_share_fill          618      618     100.000000
   F3              log_exact_last_dur          618      618     100.000000
   F3                    has_prior_af          618      618     100.000000
   F4         f4_n_prior_resolved_60m          618      618     100.000000
   F4             f4_n_prior_term_60m          618      618     100.000000
   F4      f4_raw_prior_term_rate_60m          402      618      65.048544
   F5     f5_running_mean_w6h_density          353      618      57.119741
   F5 f5_delta_w6h_density_vs_running          343      618      55.501618
   F6                   vent_rate_bpm          618      618     100.000000
   F6                     rr_rmssd_ms          618      618     100.000000
   F6                       rr_sampen          618      618     100.000000
   F6                      sqi_pass_f          618      618     100.000000
   F7                          afr_hz          618      618     100.000000
   F7                       org_index          618      618     100.000000
   F8                       f8_lad_mm          137      618      22.168285
```

---

## 6. Statistical Association Suite (`results/cox_association_results.csv`)
Cox/PWP/Stratified models (`S01`, `S07`, `S08`) use patient-clustered sandwich covariance (`cluster_robust_sandwich`). Parametric AFT models (`S06`) use **1,000-replicate cohort-stratified patient-clustered bootstrap inference** (`se_robust` = bootstrap SD, percentile 95% CI, Wald `p_value` using clustered SE, plus unclustered model SE retained for transparency):

```
model_id                  specification           term  n_episodes  n_patients  n_events  beta_or_log_tr  se_robust  hr_or_tr  ci95_lo  ci95_hi  p_value  se_unclustered_model                 inference_method
     S01              S01_Density_Alone           D_10         452         106       428       -0.047191   0.021404  0.953905 0.914715 0.994775 0.027472                   NaN          cluster_robust_sandwich
     S01               S01_Burden_Alone           B_10         452         106       428        0.001711   0.017651  1.001712 0.967650 1.036974 0.922780                   NaN          cluster_robust_sandwich
     S01        S01_Burden_Plus_Density           D_10         452         106       428       -0.055244   0.026162  0.946254 0.898955 0.996041 0.034719                   NaN          cluster_robust_sandwich
     S01 S01_Burden_Density_ConvHistory           D_10         452         106       428        0.038313   0.038003  1.039056 0.964472 1.119407 0.313391                   NaN          cluster_robust_sandwich
     S06                S06_Weibull_AFT D_10_TimeRatio         452         106       428        0.103657   0.047955  1.109220 1.008888 1.214285 0.030652              0.035739 patient_clustered_bootstrap_1000
     S06              S06_LogNormal_AFT D_10_TimeRatio         452         106       428        0.093583   0.059869  1.098102 0.969418 1.231402 0.118025              0.042146 patient_clustered_bootstrap_1000
     S06            S06_LogLogistic_AFT D_10_TimeRatio         452         106       428        0.103193   0.068927  1.108705 0.962986 1.252035 0.134358              0.043171 patient_clustered_bootstrap_1000
     S07          S07_Quadratic_Density        D_10_sq         452         106       428       -0.019116   0.011471  0.981066 0.959255 1.003373 0.095620                   NaN          cluster_robust_sandwich
     S07           S07_Density_x_Burden          D_x_B         452         106       428       -0.000991   0.006849  0.999009 0.985688 1.012510 0.884911                   NaN          cluster_robust_sandwich
     S08                S08_PWP_GapTime           D_10         452         106       428       -0.000208   0.028541  0.999792 0.945398 1.057314 0.994174                   NaN          cluster_robust_sandwich
     S08     S08_Patient_Stratified_Cox           D_10         405          59       388        0.078983   0.041598  1.082186 0.997453 1.174116 0.057604                   NaN          cluster_robust_sandwich
```

---

## 7. Within–Between Mundlak Decomposition & Prospective Reference (`results/mundlak_association_results.csv`, `prospective_density_reference_results.csv`)
```
                     specification  n_episodes  n_patients  n_patients_with_within_var  hr_within  ci95_within_lo  ci95_within_hi  p_within  hr_between  ci95_between_lo  ci95_between_hi  p_between  diff_loghr_w_minus_b  p_diff_wb_sandwich
     Full_DefinedDensity_BurdenAdj         452         106                          57   1.075905        1.015112        1.140338  0.013684    0.843581         0.771916         0.921899   0.000173              0.243261            0.000009
Full_DefinedDensity_ConvHistoryAdj         452         106                          57   1.150624        1.058339        1.250955  0.001004    0.905278         0.817962         1.001914   0.054473              0.239818            0.000008
        MultiEpisode_Ge2_BurdenAdj         405          59                          57   1.082780        1.020432        1.148937  0.008577    0.826246         0.751481         0.908450   0.000080              0.270394            0.000002
             Excl_LTAFDB_BurdenAdj         198          70                          31   0.998604        0.948526        1.051327  0.957572    0.892068         0.782880         1.016485   0.086428              0.112816            0.071179
```

```
model_id                   specification      term  n_episodes  n_patients  n_events  beta_or_log_tr  se_robust  hr_or_tr  ci95_lo  ci95_hi  p_value  se_unclustered_model        inference_method
     S03     Prospective_PastOnly_Within D_W_prosp         343          58       326        0.072588   0.039834  1.075287 0.994528 1.162605 0.068417                   NaN cluster_robust_sandwich
     S03 Prospective_PastOnly_BetweenRef D_B_prosp         343          58       326       -0.150302   0.040000  0.860448 0.795565 0.930622 0.000172                   NaN cluster_robust_sandwich
```

---

## 8. Adjustment Attenuation Cascade (`results/adjustment_attenuation_results.csv`)
```
                  model  hr_density  p_value
   S01_Pooled_BurdenAdj    0.946254 0.034719
 S01_Pooled_ConvHistAdj    1.039056 0.313391
  S02_Between_BurdenAdj    0.843581 0.000173
S02_Between_ConvHistAdj    0.905278 0.054473
```

---

## 9. Multi-Family Survival Predictive Benchmark (`results/macro_cohort_performance.csv`, `patient_bootstrap_confidence_intervals.csv`)
Fourteen active statistical/ML/deep models plus `M23_SurvivalPFN` across Arms `A1`–`A9`. LOCO Arm `A5_ConvHistory_Pers` ranking with 2,000-replicate cohort-stratified patient-clustered macro-LOCO 95% CIs (for the 8 bootstrapped models):

```
                model  macro_auroc_60m  macro_brier_60m
      M23_SurvivalPFN         0.720529         0.199307
   M17_LogisticHazard         0.713661         0.192830
   M02_ElasticNet_Cox         0.710134         0.213185
M14_LightGBM_Discrete         0.695765         0.218295
         M16_DeepSurv         0.693356         0.215505
          M04_Cloglog         0.690536         0.197180
    M03_DiscreteLogit         0.688879         0.197609
       M06_WeibullAFT         0.675942         0.207902
            M01_CoxPH         0.675420         0.214461
   M08_LogLogisticAFT         0.672909         0.207719
     M07_LogNormalAFT         0.669218         0.212863
      M13_XGBoost_AFT         0.667947         0.258370
      M12_XGBoost_Cox         0.656328         0.233227
```

### Patient-Clustered 95% CIs on LOCO Arms A3, A4, A5, A6 (`results/patient_bootstrap_confidence_intervals.csv`)
```
                model                    arm  macro_auroc_60m  ci95_macro_auroc_lo  ci95_macro_auroc_hi  macro_brier_60m  ci95_macro_brier_lo  ci95_macro_brier_hi
            M01_CoxPH         A3_ConvHistory         0.669741             0.604386             0.719298         0.215324             0.195461             0.243527
            M01_CoxPH A4_ConvHistory_Density         0.652996             0.585421             0.705913         0.220007             0.198691             0.250359
            M01_CoxPH    A5_ConvHistory_Pers         0.675420             0.605999             0.724190         0.214461             0.194476             0.242102
            M01_CoxPH        A6_Pers_Density         0.662078             0.593232             0.713269         0.218287             0.197129             0.248655
   M02_ElasticNet_Cox         A3_ConvHistory         0.708691             0.638519             0.757721         0.213882             0.195868             0.239052
   M02_ElasticNet_Cox A4_ConvHistory_Density         0.706484             0.638440             0.755407         0.213873             0.195619             0.239315
   M02_ElasticNet_Cox    A5_ConvHistory_Pers         0.710134             0.639027             0.756965         0.213185             0.195281             0.237814
   M02_ElasticNet_Cox        A6_Pers_Density         0.707958             0.637031             0.755227         0.213112             0.194775             0.238819
    M03_DiscreteLogit         A3_ConvHistory         0.676310             0.610029             0.727927         0.201666             0.180158             0.232780
    M03_DiscreteLogit A4_ConvHistory_Density         0.658822             0.592454             0.711616         0.207094             0.184349             0.240023
    M03_DiscreteLogit    A5_ConvHistory_Pers         0.688879             0.617719             0.736840         0.197609             0.175870             0.227520
    M03_DiscreteLogit        A6_Pers_Density         0.667624             0.593916             0.720734         0.201371             0.178838             0.233653
          M04_Cloglog         A3_ConvHistory         0.677644             0.610249             0.728430         0.201402             0.180399             0.232339
          M04_Cloglog A4_ConvHistory_Density         0.659818             0.592904             0.711977         0.207020             0.184581             0.239870
          M04_Cloglog    A5_ConvHistory_Pers         0.690536             0.620230             0.738577         0.197180             0.175658             0.227052
          M04_Cloglog        A6_Pers_Density         0.676440             0.606341             0.725992         0.201448             0.178968             0.233319
M14_LightGBM_Discrete         A3_ConvHistory         0.698343             0.629937             0.747259         0.209378             0.188537             0.238532
M14_LightGBM_Discrete A4_ConvHistory_Density         0.675631             0.605551             0.727485         0.214293             0.195223             0.243194
M14_LightGBM_Discrete    A5_ConvHistory_Pers         0.695765             0.626365             0.744878         0.218295             0.195365             0.249374
M14_LightGBM_Discrete        A6_Pers_Density         0.685681             0.621747             0.732462         0.219883             0.199134             0.249168
         M16_DeepSurv         A3_ConvHistory         0.697568             0.631551             0.747772         0.215899             0.196160             0.243355
         M16_DeepSurv A4_ConvHistory_Density         0.679386             0.615850             0.729817         0.219292             0.199348             0.247258
         M16_DeepSurv    A5_ConvHistory_Pers         0.693356             0.629614             0.738903         0.215505             0.198572             0.240663
         M16_DeepSurv        A6_Pers_Density         0.685298             0.618763             0.733121         0.218066             0.197748             0.245867
   M17_LogisticHazard         A3_ConvHistory         0.654936             0.587682             0.702025         0.208408             0.185950             0.242164
   M17_LogisticHazard A4_ConvHistory_Density         0.618498             0.545770             0.673926         0.203322             0.180762             0.235645
   M17_LogisticHazard    A5_ConvHistory_Pers         0.713661             0.648159             0.754989         0.192830             0.171375             0.222505
   M17_LogisticHazard        A6_Pers_Density         0.713849             0.645915             0.757023         0.193133             0.169992             0.224670
      M23_SurvivalPFN         A3_ConvHistory         0.699328             0.629212             0.750727         0.205624             0.186888             0.233334
      M23_SurvivalPFN A4_ConvHistory_Density         0.694235             0.622507             0.745981         0.206523             0.187323             0.234930
      M23_SurvivalPFN    A5_ConvHistory_Pers         0.720529             0.653203             0.764567         0.199307             0.180565             0.227613
      M23_SurvivalPFN        A6_Pers_Density         0.723819             0.656607             0.769361         0.197264             0.178224             0.225705
```

---

## 10. Genuine Pretrained SurvivalPFN Benchmark & Context Sensitivity (`results/survivalpfn_benchmark.csv`, `survivalpfn_context_sensitivity.csv`)
Executed via isolated Python 3.12 CUDA environment (`survivalpfn_v0.1.pt`, `sha256[:16]=a7b844809ad2dc5a`). Note on context-size sweep: LOCO training folds contain at most `481` episodes (`IRIDIA` held out: `392`; `LTAFDB`: `363`; `SHDB`: `481`), so `context_size = 512` already encompasses the **full available training context** rather than demonstrating asymptotic convergence beyond `512` examples.

```
   validation           model                    arm  n_episodes  n_patients  auroc_60m_pooled  brier_60m_pooled  macro_auroc_60m  macro_brier_60m  wall_seconds ckpt_sha256_prefix
         LOCO M23_SurvivalPFN              A1_Burden         618         201          0.670673          0.222521         0.621014         0.221399      2.349810   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN      A2_Burden_Density         618         201          0.654749          0.222380         0.583391         0.222430      1.819737   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN         A3_ConvHistory         618         201          0.787190          0.203547         0.699328         0.205624      1.925526   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN A4_ConvHistory_Density         618         201          0.784310          0.205050         0.694235         0.206523      1.848575   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN    A5_ConvHistory_Pers         618         201          0.800438          0.198708         0.720529         0.199307      1.685443   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN        A6_Pers_Density         618         201          0.801096          0.196520         0.723819         0.197264      1.760357   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN        A8_Pers_VentECG         618         201          0.777004          0.206111         0.696140         0.204888      1.624878   a7b844809ad2dc5a
         LOCO M23_SurvivalPFN     A9_VentECG_Density         618         201          0.768006          0.208799         0.689037         0.206900      1.674091   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN              A1_Burden         618         201          0.714288          0.201383         0.586467         0.202283      2.638928   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN      A2_Burden_Density         618         201          0.735421          0.201489         0.594105         0.202788      2.978199   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN         A3_ConvHistory         618         201          0.805439          0.180255         0.699336         0.182843      2.875192   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN A4_ConvHistory_Density         618         201          0.804639          0.181693         0.697940         0.184042      2.370008   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN    A5_ConvHistory_Pers         618         201          0.809691          0.177853         0.704536         0.179746      3.011889   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN        A6_Pers_Density         618         201          0.811069          0.177200         0.707246         0.179221      3.048690   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN        A8_Pers_VentECG         618         201          0.797816          0.182562         0.684138         0.183346      2.856667   a7b844809ad2dc5a
Patient_5Fold M23_SurvivalPFN     A9_VentECG_Density         618         201          0.798781          0.182186         0.685136         0.182927      3.227637   a7b844809ad2dc5a
```

```
                   arm context_size  seed  max_fold_train_n  actual_mean_train_n  macro_auroc_60m  macro_brier_60m                                                                                                                                            note
        A3_ConvHistory           64    17               481                 64.0         0.506634         0.314980                                                                                             subsampled to <= 64 episodes per LOCO training fold
        A3_ConvHistory           64    42               481                 64.0         0.701070         0.210278                                                                                             subsampled to <= 64 episodes per LOCO training fold
        A3_ConvHistory           64    73               481                 64.0         0.687892         0.221775                                                                                             subsampled to <= 64 episodes per LOCO training fold
        A3_ConvHistory          128    17               481                128.0         0.667461         0.196207                                                                                            subsampled to <= 128 episodes per LOCO training fold
        A3_ConvHistory          128    42               481                128.0         0.613792         0.247751                                                                                            subsampled to <= 128 episodes per LOCO training fold
        A3_ConvHistory          128    73               481                128.0         0.681317         0.205802                                                                                            subsampled to <= 128 episodes per LOCO training fold
        A3_ConvHistory          256    17               481                256.0         0.698676         0.204800                                                                                            subsampled to <= 256 episodes per LOCO training fold
        A3_ConvHistory          256    42               481                256.0         0.700890         0.218904                                                                                            subsampled to <= 256 episodes per LOCO training fold
        A3_ConvHistory          256    73               481                256.0         0.674886         0.199796                                                                                            subsampled to <= 256 episodes per LOCO training fold
        A3_ConvHistory          512    17               481                412.0         0.699328         0.205624  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
        A3_ConvHistory          512    42               481                412.0         0.699328         0.205624  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
        A3_ConvHistory          512    73               481                412.0         0.699328         0.205624  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
        A3_ConvHistory         full    17               481                412.0         0.699328         0.205624 context_size=full >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
A4_ConvHistory_Density           64    17               481                 64.0         0.506643         0.316582                                                                                             subsampled to <= 64 episodes per LOCO training fold
A4_ConvHistory_Density           64    42               481                 64.0         0.700900         0.210868                                                                                             subsampled to <= 64 episodes per LOCO training fold
A4_ConvHistory_Density           64    73               481                 64.0         0.674151         0.224097                                                                                             subsampled to <= 64 episodes per LOCO training fold
A4_ConvHistory_Density          128    17               481                128.0         0.667263         0.196011                                                                                            subsampled to <= 128 episodes per LOCO training fold
A4_ConvHistory_Density          128    42               481                128.0         0.609638         0.249757                                                                                            subsampled to <= 128 episodes per LOCO training fold
A4_ConvHistory_Density          128    73               481                128.0         0.669429         0.208878                                                                                            subsampled to <= 128 episodes per LOCO training fold
A4_ConvHistory_Density          256    17               481                256.0         0.686239         0.206492                                                                                            subsampled to <= 256 episodes per LOCO training fold
A4_ConvHistory_Density          256    42               481                256.0         0.694122         0.220948                                                                                            subsampled to <= 256 episodes per LOCO training fold
A4_ConvHistory_Density          256    73               481                256.0         0.670375         0.200306                                                                                            subsampled to <= 256 episodes per LOCO training fold
A4_ConvHistory_Density          512    17               481                412.0         0.694235         0.206523  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
A4_ConvHistory_Density          512    42               481                412.0         0.694235         0.206523  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
A4_ConvHistory_Density          512    73               481                412.0         0.694235         0.206523  context_size=512 >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
A4_ConvHistory_Density         full    17               481                412.0         0.694235         0.206523 context_size=full >= max_fold_train_n=481; equals full available LOCO training context (held-out train sizes: IRIDIA=392, LTAFDB=363, SHDB=481)
```

---

## 11. Factorial Feature-Arm & Head-to-Head Model Contrasts (`results/paired_feature_arm_contrasts.csv`, `head_to_head_model_contrasts.csv`)
All contrasts use 2,000 cohort-stratified patient-clustered replicates computing **both** equal-cohort `delta_macro_auroc` / `delta_macro_brier` and pooled deltas inside every replicate, explicitly covering `M17_LogisticHazard` and `M23_SurvivalPFN`:

```
                model                                     contrast  delta_macro_auroc  ci95_delta_macro_auroc_lo  ci95_delta_macro_auroc_hi  delta_macro_brier  ci95_delta_macro_brier_lo  ci95_delta_macro_brier_hi
            M01_CoxPH         B_minus_A_Density_Beyond_ConvHistory          -0.016745                  -0.038235                   0.002692           0.004683                  -0.000038                   0.009859
            M01_CoxPH C_minus_A_Personalization_Beyond_ConvHistory           0.005679                  -0.014178                   0.020875          -0.000863                  -0.004044                   0.001655
            M01_CoxPH     D_minus_C_Density_Beyond_Personalization          -0.013342                  -0.032637                   0.006276           0.003827                  -0.001244                   0.009559
   M02_ElasticNet_Cox         B_minus_A_Density_Beyond_ConvHistory          -0.002207                  -0.011971                   0.008851          -0.000010                  -0.002490                   0.002800
   M02_ElasticNet_Cox C_minus_A_Personalization_Beyond_ConvHistory           0.001443                  -0.015627                   0.013806          -0.000697                  -0.003004                   0.001443
   M02_ElasticNet_Cox     D_minus_C_Density_Beyond_Personalization          -0.002176                  -0.013269                   0.009059          -0.000073                  -0.002669                   0.002871
    M03_DiscreteLogit         B_minus_A_Density_Beyond_ConvHistory          -0.017488                  -0.037020                   0.000764           0.005428                   0.000316                   0.010998
    M03_DiscreteLogit C_minus_A_Personalization_Beyond_ConvHistory           0.012569                  -0.021734                   0.036594          -0.004057                  -0.009999                   0.000931
    M03_DiscreteLogit     D_minus_C_Density_Beyond_Personalization          -0.021255                  -0.044712                   0.000965           0.003762                  -0.001284                   0.009447
          M04_Cloglog         B_minus_A_Density_Beyond_ConvHistory          -0.017826                  -0.037653                   0.000258           0.005618                   0.000526                   0.011046
          M04_Cloglog C_minus_A_Personalization_Beyond_ConvHistory           0.012893                  -0.020276                   0.035926          -0.004222                  -0.010042                   0.000757
          M04_Cloglog     D_minus_C_Density_Beyond_Personalization          -0.014096                  -0.032451                   0.002466           0.004268                  -0.000601                   0.009757
M14_LightGBM_Discrete         B_minus_A_Density_Beyond_ConvHistory          -0.022712                  -0.060033                   0.013722           0.004915                  -0.002724                   0.012577
M14_LightGBM_Discrete C_minus_A_Personalization_Beyond_ConvHistory          -0.002579                  -0.033603                   0.026487           0.008917                   0.001890                   0.016616
M14_LightGBM_Discrete     D_minus_C_Density_Beyond_Personalization          -0.010083                  -0.033320                   0.015172           0.001587                  -0.005715                   0.008421
         M16_DeepSurv         B_minus_A_Density_Beyond_ConvHistory          -0.018181                  -0.035627                  -0.000350           0.003394                  -0.001714                   0.008834
         M16_DeepSurv C_minus_A_Personalization_Beyond_ConvHistory          -0.004211                  -0.032186                   0.024456          -0.000394                  -0.008837                   0.007303
         M16_DeepSurv     D_minus_C_Density_Beyond_Personalization          -0.008059                  -0.033195                   0.014159           0.002561                  -0.003950                   0.009113
   M17_LogisticHazard         B_minus_A_Density_Beyond_ConvHistory          -0.036438                  -0.064177                  -0.009602          -0.005086                  -0.010754                   0.000501
   M17_LogisticHazard C_minus_A_Personalization_Beyond_ConvHistory           0.058724                   0.018220                   0.094229          -0.015578                  -0.028735                  -0.004781
   M17_LogisticHazard     D_minus_C_Density_Beyond_Personalization           0.000188                  -0.017759                   0.018398           0.000303                  -0.006050                   0.007056
      M23_SurvivalPFN         B_minus_A_Density_Beyond_ConvHistory          -0.005093                  -0.016178                   0.006710           0.000899                  -0.001387                   0.003348
      M23_SurvivalPFN C_minus_A_Personalization_Beyond_ConvHistory           0.021201                  -0.011967                   0.049862          -0.006318                  -0.011564                  -0.000701
      M23_SurvivalPFN     D_minus_C_Density_Beyond_Personalization           0.003291                  -0.004562                   0.011281          -0.002042                  -0.003665                  -0.000328
```

### Head-to-Head Model Contrasts (`results/head_to_head_model_contrasts.csv`, LOCO)
```
                arm                                       contrast  delta_macro_auroc  ci95_delta_macro_auroc_lo  ci95_delta_macro_auroc_hi  delta_macro_brier  ci95_delta_macro_brier_lo  ci95_delta_macro_brier_hi
     A3_ConvHistory       M23_SurvivalPFN_minus_M17_LogisticHazard           0.044391                  -0.010369                   0.096134          -0.002784                  -0.016029                   0.009497
     A3_ConvHistory        M23_SurvivalPFN_minus_M03_DiscreteLogit           0.023017                  -0.023484                   0.064470           0.003959                  -0.007254                   0.015023
     A3_ConvHistory       M23_SurvivalPFN_minus_M02_ElasticNet_Cox          -0.009363                  -0.048436                   0.028864          -0.008258                  -0.016179                   0.000910
     A3_ConvHistory     M17_LogisticHazard_minus_M03_DiscreteLogit          -0.021374                  -0.059099                   0.011251           0.006743                  -0.003978                   0.018519
     A3_ConvHistory M17_LogisticHazard_minus_M14_LightGBM_Discrete          -0.043407                  -0.089139                   0.003743          -0.000970                  -0.014324                   0.014134
A5_ConvHistory_Pers       M23_SurvivalPFN_minus_M17_LogisticHazard           0.006868                  -0.019781                   0.038760           0.006477                  -0.001341                   0.014570
A5_ConvHistory_Pers        M23_SurvivalPFN_minus_M03_DiscreteLogit           0.031650                   0.002472                   0.064928           0.001698                  -0.008157                   0.011406
A5_ConvHistory_Pers       M23_SurvivalPFN_minus_M02_ElasticNet_Cox           0.010395                  -0.016044                   0.041598          -0.013878                  -0.021401                  -0.004468
A5_ConvHistory_Pers     M17_LogisticHazard_minus_M03_DiscreteLogit           0.024782                   0.000332                   0.049513          -0.004779                  -0.012706                   0.003526
A5_ConvHistory_Pers M17_LogisticHazard_minus_M14_LightGBM_Discrete           0.017896                  -0.011845                   0.041544          -0.025465                  -0.034824                  -0.016614
```

---

## 12. Sequential Personalization & A5 Feature-Redundancy Ablation (`results/personalization_benchmark.csv`, `personalization_feature_ablation.csv`)
Because `f4_n_prior_resolved_60m == f4_n_prior_term_60m + f4_n_prior_nonterm_60m` identically, we ablated `A5` into non-redundant subsets (`A5_Pers_NonRedundant` dropping `resolved`, `A5_Pers_Compact_ResEB`, `A5_Pers_EB_Only`) across `M01`, `M03`, `M14`, `M17`, and `M23`:

```
prior_resolved_stratum  n_episodes  n_patients
               0_prior         216         201
               1_prior          87          85
               2_prior          52          51
          3_to_5_prior          96          41
             gt5_prior         167          18
```

```
prior_resolved_stratum                                      model  n_episodes  n_patients  auroc_60m  brier_60m
               0_prior              M00_EmpiricalBayes__A1_Burden         216         201   0.344860   0.429598
               0_prior          M03_DiscreteLogit__A3_ConvHistory         216         201   0.670411   0.218059
               0_prior     M03_DiscreteLogit__A5_ConvHistory_Pers         216         201   0.676929   0.211274
               0_prior M14_LightGBM_Discrete__A5_ConvHistory_Pers         216         201   0.617978   0.244615
               0_prior         M17_LogisticHazard__A3_ConvHistory         216         201   0.646402   0.218978
               0_prior    M17_LogisticHazard__A5_ConvHistory_Pers         216         201   0.635066   0.205274
               0_prior            M23_SurvivalPFN__A3_ConvHistory         216         201   0.644236   0.219540
               0_prior       M23_SurvivalPFN__A5_ConvHistory_Pers         216         201   0.632947   0.224244
          3_to_5_prior              M00_EmpiricalBayes__A1_Burden          96          41   0.754710   0.182989
          3_to_5_prior          M03_DiscreteLogit__A3_ConvHistory          96          41   0.782807   0.185620
          3_to_5_prior     M03_DiscreteLogit__A5_ConvHistory_Pers          96          41   0.778392   0.181923
          3_to_5_prior M14_LightGBM_Discrete__A5_ConvHistory_Pers          96          41   0.679495   0.207397
          3_to_5_prior         M17_LogisticHazard__A3_ConvHistory          96          41   0.717781   0.206871
          3_to_5_prior    M17_LogisticHazard__A5_ConvHistory_Pers          96          41   0.737416   0.195533
          3_to_5_prior            M23_SurvivalPFN__A3_ConvHistory          96          41   0.766005   0.199937
          3_to_5_prior       M23_SurvivalPFN__A5_ConvHistory_Pers          96          41   0.781873   0.186882
             gt5_prior              M00_EmpiricalBayes__A1_Burden         167          18   0.646807   0.120496
             gt5_prior          M03_DiscreteLogit__A3_ConvHistory         167          18   0.600827   0.132117
             gt5_prior     M03_DiscreteLogit__A5_ConvHistory_Pers         167          18   0.561219   0.137372
             gt5_prior M14_LightGBM_Discrete__A5_ConvHistory_Pers         167          18   0.570340   0.130911
             gt5_prior         M17_LogisticHazard__A3_ConvHistory         167          18   0.683384   0.133970
             gt5_prior    M17_LogisticHazard__A5_ConvHistory_Pers         167          18   0.697007   0.117371
             gt5_prior            M23_SurvivalPFN__A3_ConvHistory         167          18   0.676358   0.139858
             gt5_prior       M23_SurvivalPFN__A5_ConvHistory_Pers         167          18   0.727245   0.128882
```

### A5 History-Block Redundancy Ablation (LOCO, `results/personalization_feature_ablation.csv`)
```
validation                 model                             arm  n_features  macro_auroc_60m  macro_brier_60m  auroc_60m_pooled  brier_60m_pooled
      LOCO             M01_CoxPH A5_ConvHistory_Pers_Full_11feat          11         0.675420         0.214461          0.769905          0.215660
      LOCO     M03_DiscreteLogit A5_ConvHistory_Pers_Full_11feat          11         0.688879         0.197609          0.786399          0.197201
      LOCO M14_LightGBM_Discrete A5_ConvHistory_Pers_Full_11feat          11         0.695765         0.218295          0.764627          0.220009
      LOCO    M17_LogisticHazard A5_ConvHistory_Pers_Full_11feat          11         0.713661         0.192830          0.788216          0.192699
      LOCO       M23_SurvivalPFN A5_ConvHistory_Pers_Full_11feat          11         0.720529         0.199307          0.800438          0.198708
      LOCO             M01_CoxPH            A5_Pers_NonRedundant          10         0.675420         0.214460          0.769894          0.215660
      LOCO             M01_CoxPH           A5_Pers_Compact_ResEB           9         0.676171         0.214498          0.770193          0.215697
      LOCO             M01_CoxPH                 A5_Pers_EB_Only           8         0.676548         0.213358          0.773387          0.214391
      LOCO     M03_DiscreteLogit            A5_Pers_NonRedundant          10         0.683573         0.197134          0.785239          0.196665
      LOCO     M03_DiscreteLogit           A5_Pers_Compact_ResEB           9         0.691674         0.196567          0.788494          0.196034
      LOCO     M03_DiscreteLogit                 A5_Pers_EB_Only           8         0.697371         0.194142          0.795103          0.193114
      LOCO M14_LightGBM_Discrete            A5_Pers_NonRedundant          10         0.685474         0.218090          0.760725          0.220630
      LOCO M14_LightGBM_Discrete           A5_Pers_Compact_ResEB           9         0.705169         0.215539          0.769233          0.216998
      LOCO M14_LightGBM_Discrete                 A5_Pers_EB_Only           8         0.695698         0.213108          0.772802          0.214092
      LOCO    M17_LogisticHazard            A5_Pers_NonRedundant          10         0.692545         0.196893          0.785700          0.196522
      LOCO    M17_LogisticHazard           A5_Pers_Compact_ResEB           9         0.689963         0.196649          0.789034          0.197199
      LOCO    M17_LogisticHazard                 A5_Pers_EB_Only           8         0.673307         0.189682          0.783745          0.190668
      LOCO       M23_SurvivalPFN            A5_Pers_NonRedundant          10         0.719850         0.199889          0.797867          0.199507
      LOCO       M23_SurvivalPFN           A5_Pers_Compact_ResEB           9         0.714919         0.201054          0.798679          0.200481
      LOCO       M23_SurvivalPFN                 A5_Pers_EB_Only           8         0.718278         0.203394          0.795634          0.202530
```

---

## 13. External Cohort Transportability (`results/cohort_specific_performance.csv`)
```
validation cohort                 model                 arm  n_episodes  n_patients  auroc_60m  brier_60m
      LOCO IRIDIA             M01_CoxPH      A3_ConvHistory         226         121   0.652088   0.255170
      LOCO LTAFDB             M01_CoxPH      A3_ConvHistory         255          37   0.678189   0.183949
      LOCO   SHDB             M01_CoxPH      A3_ConvHistory         137          43   0.678947   0.206852
      LOCO IRIDIA             M01_CoxPH A5_ConvHistory_Pers         226         121   0.654273   0.254596
      LOCO LTAFDB             M01_CoxPH A5_ConvHistory_Pers         255          37   0.687527   0.182610
      LOCO   SHDB             M01_CoxPH A5_ConvHistory_Pers         137          43   0.684461   0.206176
      LOCO IRIDIA     M03_DiscreteLogit      A3_ConvHistory         226         121   0.682759   0.204807
      LOCO LTAFDB     M03_DiscreteLogit      A3_ConvHistory         255          37   0.660708   0.189465
      LOCO   SHDB     M03_DiscreteLogit      A3_ConvHistory         137          43   0.685464   0.210725
      LOCO IRIDIA     M03_DiscreteLogit A5_ConvHistory_Pers         226         121   0.691690   0.197220
      LOCO LTAFDB     M03_DiscreteLogit A5_ConvHistory_Pers         255          37   0.669182   0.192580
      LOCO   SHDB     M03_DiscreteLogit A5_ConvHistory_Pers         137          43   0.705764   0.203027
      LOCO IRIDIA M14_LightGBM_Discrete      A3_ConvHistory         226         121   0.712759   0.235594
      LOCO LTAFDB M14_LightGBM_Discrete      A3_ConvHistory         255          37   0.680642   0.186254
      LOCO   SHDB M14_LightGBM_Discrete      A3_ConvHistory         137          43   0.701629   0.206286
      LOCO IRIDIA M14_LightGBM_Discrete A5_ConvHistory_Pers         226         121   0.697150   0.257909
      LOCO LTAFDB M14_LightGBM_Discrete A5_ConvHistory_Pers         255          37   0.670219   0.193278
      LOCO   SHDB M14_LightGBM_Discrete A5_ConvHistory_Pers         137          43   0.719925   0.203698
      LOCO IRIDIA    M17_LogisticHazard      A3_ConvHistory         226         121   0.636908   0.216727
      LOCO LTAFDB    M17_LogisticHazard      A3_ConvHistory         255          37   0.658227   0.179238
      LOCO   SHDB    M17_LogisticHazard      A3_ConvHistory         137          43   0.669674   0.229260
      LOCO IRIDIA    M17_LogisticHazard A5_ConvHistory_Pers         226         121   0.678573   0.208371
      LOCO LTAFDB    M17_LogisticHazard A5_ConvHistory_Pers         255          37   0.717797   0.173092
      LOCO   SHDB    M17_LogisticHazard A5_ConvHistory_Pers         137          43   0.744612   0.197027
      LOCO IRIDIA       M23_SurvivalPFN      A3_ConvHistory         226         121   0.720432   0.210208
      LOCO LTAFDB       M23_SurvivalPFN      A3_ConvHistory         255          37   0.676047   0.190598
      LOCO   SHDB       M23_SurvivalPFN      A3_ConvHistory         137          43   0.701504   0.216068
      LOCO IRIDIA       M23_SurvivalPFN A5_ConvHistory_Pers         226         121   0.707051   0.211387
      LOCO LTAFDB       M23_SurvivalPFN A5_ConvHistory_Pers         255          37   0.709422   0.183395
      LOCO   SHDB       M23_SurvivalPFN A5_ConvHistory_Pers         137          43   0.745113   0.203138
```

---

## 14. Calibration & Computational Efficiency (`results/calibration_results.csv`, `computational_efficiency.csv`)
Calibration reports three distinct quantities: weighted **calibration-in-the-large probability difference** (`mean_obs_60m - mean_pred_60m`), true **logistic calibration intercept** (`offset=logit(p)` GLM in log-odds), and **logistic calibration slope**. LOCO models systematically overpredict 60-minute termination probability (`mean_obs_60m = 0.5168`; `M17_LogisticHazard` `A5` mean_pred `0.5941`, prob diff `-0.0773`, logit intercept `-0.4246`, slope `0.885`; `M23_SurvivalPFN` `A5` prob diff `-0.0530`, logit intercept `-0.2428`, slope `1.569`).

```
validation                 model                 arm  mean_obs_60m  mean_pred_60m  cal_in_the_large_prob_diff  cal_logit_intercept  cal_slope
      LOCO             M01_CoxPH      A3_ConvHistory      0.516757       0.643540                   -0.126783            -0.618876   1.138908
      LOCO             M01_CoxPH A5_ConvHistory_Pers      0.516757       0.640667                   -0.123910            -0.616438   1.006527
      LOCO    M02_ElasticNet_Cox      A3_ConvHistory      0.516757       0.638631                   -0.121874            -0.568552   1.471833
      LOCO    M02_ElasticNet_Cox A5_ConvHistory_Pers      0.516757       0.637520                   -0.120763            -0.570857   1.305967
      LOCO     M03_DiscreteLogit      A3_ConvHistory      0.516757       0.618241                   -0.101484            -0.549364   0.844185
      LOCO     M03_DiscreteLogit A5_ConvHistory_Pers      0.516757       0.603205                   -0.086448            -0.473067   0.726378
      LOCO           M04_Cloglog      A3_ConvHistory      0.516757       0.616594                   -0.099837            -0.536286   0.855936
      LOCO           M04_Cloglog A5_ConvHistory_Pers      0.516757       0.600932                   -0.084175            -0.456890   0.749349
      LOCO M14_LightGBM_Discrete      A3_ConvHistory      0.516757       0.635891                   -0.119134            -0.630263   0.813279
      LOCO M14_LightGBM_Discrete A5_ConvHistory_Pers      0.516757       0.651721                   -0.134964            -0.741412   0.697846
      LOCO          M16_DeepSurv      A3_ConvHistory      0.516757       0.653394                   -0.136637            -0.678027   1.123000
      LOCO          M16_DeepSurv A5_ConvHistory_Pers      0.516757       0.611510                   -0.094753            -0.456684   1.032520
      LOCO    M17_LogisticHazard      A3_ConvHistory      0.516757       0.596053                   -0.079296            -0.412660   0.862558
      LOCO    M17_LogisticHazard A5_ConvHistory_Pers      0.516757       0.594082                   -0.077325            -0.424551   0.884801
      LOCO       M23_SurvivalPFN      A3_ConvHistory      0.516757       0.570147                   -0.053390            -0.242250   1.530051
      LOCO       M23_SurvivalPFN A5_ConvHistory_Pers      0.516757       0.569792                   -0.053035            -0.242824   1.568787
```

```
                model  wall_seconds device
      M00_KaplanMeier      0.152099    cpu
   M00_EmpiricalBayes      0.075188    cpu
            M01_CoxPH      8.791439    cpu
   M02_ElasticNet_Cox     41.834718    cpu
    M03_DiscreteLogit      5.623058    cpu
          M04_Cloglog      6.171220    cpu
       M06_WeibullAFT     26.374162    cpu
     M07_LogNormalAFT     34.360011    cpu
   M08_LogLogisticAFT     22.815389    cpu
      M12_XGBoost_Cox     71.446684    cpu
      M13_XGBoost_AFT     80.595533    cpu
M14_LightGBM_Discrete    207.712515    cpu
         M16_DeepSurv     26.928860   cuda
   M17_LogisticHazard     23.669792   cuda
```

---

## 15. Sensitivity Analyses (`results/sensitivity_analysis_results.csv`)
```
          sensitivity_id                                             name  n_episodes  n_patients        hr  ci95_lo  ci95_hi      p_value               note
         S01_Excl_LTAFDB                                   Exclude LTAFDB         198          70  0.938865 0.860234 1.024683 1.574780e-01                NaN
           S02_Excl_SHDB                                  Exclude SHDB-AF         334          73  0.947686 0.892475 1.006312 7.933704e-02                NaN
         S03_Excl_IRIDIA                                Exclude IRIDIA-AF         372          69  0.947386 0.897426 1.000128 5.054015e-02                NaN
         S04_MultiEp_Ge2       Patients with >=2 defined-density episodes         405          59  0.964361 0.915987 1.015290 1.669463e-01                NaN
  S05_WithinVar_Patients   Patients with within-patient density variation         401          57  1.082711 1.020293 1.148948 8.712598e-03                NaN
       S06_MultiRun_Hist                       Histories with >=2 AF runs         387          80  0.975081 0.919543 1.033974 3.990053e-01                NaN
    S07_Prosp_Ref_Within Prospective past-only density reference (within)         343          58  1.075284 0.994535 1.162588 6.839271e-02                NaN
S08_Patient_Weighted_Cox         Patient-balanced weighted Cox (w=1/n_ep)         452         106  0.916478 0.850858 0.987158 2.139252e-02                NaN
        S09_Lookback_30m                          Historical lookback 30m         393          82  0.895796 0.857645 0.935644 7.205777e-07                NaN
         S09_Lookback_1h                           Historical lookback 1h         406          89  0.881916 0.844756 0.920711 1.058146e-08                NaN
         S09_Lookback_3h                           Historical lookback 3h         431          96  0.903749 0.869053 0.939831 4.043088e-07                NaN
         S10_Horizon_15m                          Censored at 15m horizon         452         106  0.953923 0.871160 1.044549 3.083294e-01                NaN
         S10_Horizon_30m                          Censored at 30m horizon         452         106  0.947525 0.879375 1.020958 1.569590e-01                NaN
        S10_Horizon_120m                         Censored at 120m horizon         452         106  0.946775 0.894045 1.002616 6.139408e-02                NaN
        S11_Landmark_15m            Conditional on surviving 15m landmark         272          96  0.950109 0.902477 1.000256 5.114525e-02                NaN
        S11_Landmark_30m            Conditional on surviving 30m landmark         196          92  0.950069 0.893353 1.010385 1.028887e-01                NaN
  S12_Complete60m_Subset Complete 60m outcome subset (no prior censoring)         443         106  0.947118 0.900143 0.996545 3.631715e-02                NaN
         S13_PH_Test_D10                      Schoenfeld PH test for D_10         452         106  1.000000      NaN      NaN 7.270014e-01   PH test p=0.7270
    S14_Collinearity_D_B                          Pearson corr & VIF(D,B)         452         106 -0.576572      NaN      NaN          NaN r=-0.577, VIF=1.50
      S15_Nonlinear_D_sq                           Quadratic density term         452         106  0.981073 0.959266 1.003375 9.567470e-02                NaN
     S16_Interaction_DxB                     Density x Burden interaction         452         106  0.999009 0.985689 1.012508 8.848274e-01                NaN
            S17_High_SQI              Restricted to SQI-pass ECG segments         421         101  0.939646 0.892432 0.989358 1.794492e-02                NaN
  S22_Excl_Top3_Patients             Exclude top-3 episode-count patients         364         103  0.941898 0.892055 0.994525 3.093519e-02                NaN
      S24_Butkuviene_Agg                   Butkuviene aggregation vs D_10         452         106  1.000091 0.999976 1.000207 1.219581e-01                NaN
         S25_EWA_60m_Adj           Density adjusted for EWA 60m occupancy         452         106  0.931720 0.883954 0.982067 8.440271e-03                NaN
```

---

## 16. Model Execution & Failure Registry (`results/model_execution_status.csv`)
```
                   model   status                                                  note
         M00_KaplanMeier EXECUTED                                    Completed in 0.15s
      M00_EmpiricalBayes EXECUTED                                    Completed in 0.08s
               M01_CoxPH EXECUTED                                    Completed in 8.79s
      M02_ElasticNet_Cox EXECUTED                                   Completed in 41.83s
       M03_DiscreteLogit EXECUTED                                    Completed in 5.62s
             M04_Cloglog EXECUTED                                    Completed in 6.17s
          M06_WeibullAFT EXECUTED                                   Completed in 26.37s
        M07_LogNormalAFT EXECUTED                                   Completed in 34.36s
      M08_LogLogisticAFT EXECUTED                                   Completed in 22.82s
         M12_XGBoost_Cox EXECUTED                                   Completed in 71.45s
         M13_XGBoost_AFT EXECUTED                                   Completed in 80.60s
   M14_LightGBM_Discrete EXECUTED                                  Completed in 207.71s
            M16_DeepSurv EXECUTED                                   Completed in 26.93s
      M17_LogisticHazard EXECUTED                                   Completed in 23.67s
                 M09_RSF  BLOCKED scikit-survival (sksurv) not installed in environment
      M10_ExtraSurvTrees  BLOCKED scikit-survival (sksurv) not installed in environment
                M11_GBSA  BLOCKED scikit-survival (sksurv) not installed in environment
            M15_CatBoost  BLOCKED                 catboost not installed in environment
M22_DeepSurvivalMachines  BLOCKED           auton-survival not installed in environment
        M24_TabPFN_Fixed  BLOCKED                   tabpfn not installed in environment
     M25_TabPFN_Discrete  BLOCKED                   tabpfn not installed in environment
              M26_TabICL  BLOCKED                   tabicl not installed in environment
```

---

## 17. Limitations & Reproducibility Scope
1. **Sample Size & Cohort Imbalance:** Only `452` of `618` landmark episodes (`106` patients) have defined 6-hour pre-onset density, and only `57` patients exhibit within-patient density variation (`31` outside `LTAFDB`).
2. **External Calibration Drift:** Negative LOCO probability differences (`-0.07` to `-0.23`) and negative logit intercepts indicate baseline hazard shift across Holter cohorts, requiring local baseline recalibration prior to clinical use.
3. **Blocked Survival Libraries:** `sksurv`, `catboost`, `auton-survival`, `tabpfn`, and `tabicl` were unavailable in the runtime environment and logged explicitly as `BLOCKED`.
4. **Upstream Data Dependencies:** While scripts resolve repository paths dynamically via `Path(__file__).resolve().parents[3]`, reproducing Stage 1 from scratch depends on upstream frozen artifacts (`experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/`, `experiments/density_af_hrs2027/ml_benchmark_dataset.parquet`, `survivalpfn_v0.1.pt`, and optional `SHDB_META_PATH`). Downstream Stages 2–5 (`02`, `03`, `04`, `04b`, `05`, `06`) run self-contained from `results/canonical_episode_manifest.parquet`.

---

## 18. Revised HRS 2027 Abstracts (Clinician, Methods, and Conservative Versions)

### 18.1 Clinician-Focused Abstract (1610 chars)
Background: Atrial fibrillation (AF) density quantifies episode clustering beyond cumulative burden, but whether it predicts episode termination beyond longitudinal episode history is unclear.
Objective: To test whether AF density adds prognostic value beyond episode history and whether patient-specific termination history improves prediction.
Methods: Across IRIDIA-AF, SHDB-AF, and LTAFDB (349 recordings, 329 patients), we analyzed 618 AF episodes surviving a 6-minute landmark (452 with defined 6-hour pre-onset density, 106 patients). Post-landmark follow-up associations used cluster-robust Cox models; 60-minute termination prediction used leave-one-cohort-out (LOCO) survival validation with 2,000-replicate patient-clustered bootstraps.
Results: Higher 6-hour density was associated with lower post-landmark termination hazard after burden adjustment (HR 0.946 per +0.10 density, 95% CI 0.899-0.996), reflecting between-patient differences (HR 0.844) that attenuated after conventional-history adjustment (pooled HR 1.039, p=0.313). In 60-minute LOCO prediction, adding density did not improve AUROC beyond conventional history across LogisticHazard (0.655 to 0.618; delta -0.036) or SurvivalPFN (0.699 to 0.694). Conversely, adding prior patient termination outcomes improved LogisticHazard (0.655 to 0.714, delta +0.059, 95% CI +0.018 to +0.094) and SurvivalPFN (0.699 to 0.721, delta +0.021).
Conclusion: Longitudinal episode history drives patient-specific termination prediction, whereas AF density acts primarily as a marker of between-patient persistence rather than an independent predictor.

### 18.2 Methods-Focused Abstract (1350 chars)
Background: Whether nonlinear or foundation survival models extract prognostic signal from Charitos AF density missed by Cox models remains untested.
Methods: Using a zero-lookahead 6-minute landmark design (618 episodes, 201 patients, 3 Holter cohorts) with corrected (b0, b1] discrete-time event-bin boundaries, we benchmarked 15 survival implementations including LogisticHazard and pretrained SurvivalPFN across factorial arms (A1 burden through A9 ECG+density). Equal-cohort macro 60-minute IPCW AUROC and Brier differences were evaluated via 2,000 cohort-stratified patient-clustered LOCO bootstraps.
Results: Adding Charitos density to conventional (A4 vs A3) or personalized (A6 vs A5) history yielded no macro-LOCO gain in LogisticHazard (A4-A3 delta -0.036 [-0.064, -0.010]), SurvivalPFN (-0.005 [-0.016, +0.007]), or DiscreteLogit (0.676 to 0.659). Incorporating prior resolved termination history (A5 vs A3) improved macro AUROC in LogisticHazard (delta +0.059, 95% CI +0.018 to +0.094; Brier 0.208 to 0.193) and SurvivalPFN (delta +0.021, 95% CI -0.012 to +0.050), with no significant head-to-head difference between SurvivalPFN and LogisticHazard (delta +0.007, 95% CI -0.020 to +0.039).
Conclusion: Longitudinal patient termination history consistently outperforms AF density across discrete-time neural and foundation survival models.

### 18.3 Conservative Abstract (1304 chars)
Background: Pre-onset AF density relates to AF termination in unadjusted analyses, but its robustness to episode-history adjustment and out-of-cohort calibration is uncertain.
Methods: Across IRIDIA-AF, SHDB-AF, and LTAFDB (618 6-minute landmark episodes; 452 with defined 6-hour density), we evaluated cluster-robust Cox associations over post-landmark follow-up, Mundlak within-between models, 25 sensitivities, and 60-minute LOCO survival prediction across 15 models with 2,000 patient-clustered macro bootstraps.
Results: Burden-adjusted pooled Cox (HR 0.946, p=0.035) and between-patient (HR 0.844, p=0.0002) associations attenuated after conventional-history adjustment (pooled HR 1.039, p=0.313; between HR 0.905, p=0.054), while within-patient effects vanished outside LTAFDB (HR 0.999, p=0.958) and were uncertain with past-only references (HR 1.075, p=0.068). In 60-minute prediction, density failed to improve macro-LOCO AUROC beyond conventional history, whereas prior episode outcomes improved LogisticHazard (0.714) and SurvivalPFN (0.721), despite cross-cohort probability overprediction (calibration prob diff -0.077 and -0.053).
Conclusion: Personalized AF termination prediction benefits from longitudinal episode history rather than AF density, subject to local baseline recalibration.
