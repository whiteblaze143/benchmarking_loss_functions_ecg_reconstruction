# Does the Prognostic Value of AF Density Depend on Observation Window Duration? — Master Report

## 1. Key Measurement Discovery: Complete vs `>= 95%` Coverage & Composition
- Under strict `100%` complete coverage (`unk == 0`), multiday eligibility falls sharply from `553` density-defined episodes (`6h`) to `87` (`24h`, `27` pts), `29` (`48h`, `19` pts), and only `9` (`72h`, infeasible), because nearly all 48–120h Zenodo windows contain brief `< 5%` ECG dropouts.
- Under `>= 95%` known-time coverage (chronological elapsed window `W`), multiday eligibility retains **`163` defined episodes (`33` pts) at `48h`** (`5.62x` episodes, `+73.7%` patients vs `100%` coverage), `117` (`24` pts) at `72h`, and `41` (`9` pts) at `120h`, while single-run `density = 1.0` saturation drops from `14.0%` (`6h` pooled) / `53.8%` (`IRIDIA 6h`) down to **`8.6%` (`48h` pooled)** and **`3.7%` (`ZENODO 48h`)**.
- **Important limitation:** `136` of `163` (`83.4%`) 48h episodes come from the mapped `ZENODO` cohort; therefore the 48h analysis is predominantly a Zenodo-anchored exploratory extension (`INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL`), not a balanced multicohort external validation. The 0/1 AF-label polarity is confirmed. Spitaler et al.'s `97.22%` AF occupancy rule does not validate `97.22%` known-rhythm coverage.

## 2. 48h Missing-Rhythm Assignments & Matched-Window Cox (`6h vs 24h/48h`)
```
                      setting  n_episodes  n_patients  hr_cohort_strat    ci_lo    ci_hi        p  hr_pt_strat     pt_p
         unk_as_nonaf_chronoW         163          33         0.880687 0.805456 0.962944 0.005290     1.010270 0.840740
            unk_as_af_chronoW         168          35         0.874207 0.793704 0.962876 0.006381     0.990142 0.815496
unk_agree_bridge_300s_chronoW         163          33         0.880737 0.805526 0.962970 0.005295     1.010824 0.832725
                 known_concat         163          33         0.880003 0.805001 0.961992 0.004915     1.010161 0.842641
```
```
  coverage_regime        comparison window_evaluated  n_episodes  n_patients       hr    ci_lo    ci_hi        p
    100pct_Strict Matched_6h_vs_24h               6h          68          19 0.986777 0.882218 1.103727 0.815807
    100pct_Strict Matched_6h_vs_24h              24h          68          19 1.019965 0.942981 1.103233 0.621510
95pct_ChronoNonAF Matched_6h_vs_48h               6h         135          21 0.922716 0.760546 1.119466 0.414711
95pct_ChronoNonAF Matched_6h_vs_48h              48h         135          21 0.909868 0.824298 1.004321 0.060870
```

## 3. Prediction Takeaway (`M17_LogisticHazard`)
```
                                   regime                         arm  auroc_corrected  delta_vs_E_A5  delta_ci_lo  delta_ci_hi
Matched_48h_95pct_ChronoNonAF_PtGroupedCV     A_Short6h_BurdenDensity         0.338705            NaN          NaN          NaN
Matched_48h_95pct_ChronoNonAF_PtGroupedCV       B_LongW_BurdenDensity         0.560406       0.221700     0.030592     0.368365
Matched_48h_95pct_ChronoNonAF_PtGroupedCV               E_ConvPers_A5         0.450552            NaN          NaN          NaN
Matched_48h_95pct_ChronoNonAF_PtGroupedCV    F_E_plus_Short6h_Density         0.428277      -0.022274    -0.115944     0.085146
Matched_48h_95pct_ChronoNonAF_PtGroupedCV      G_E_plus_LongW_Density         0.517658       0.067106    -0.027835     0.244152
Matched_48h_95pct_ChronoNonAF_PtGroupedCV H_E_plus_Multiscale_Density         0.532830       0.082279    -0.030989     0.279303
    Matched_48h_95pct_UnkAsAF_PtGroupedCV     A_Short6h_BurdenDensity         0.422789            NaN          NaN          NaN
    Matched_48h_95pct_UnkAsAF_PtGroupedCV       B_LongW_BurdenDensity         0.589316       0.166527    -0.049897     0.344827
    Matched_48h_95pct_UnkAsAF_PtGroupedCV               E_ConvPers_A5         0.582306            NaN          NaN          NaN
    Matched_48h_95pct_UnkAsAF_PtGroupedCV    F_E_plus_Short6h_Density         0.510246      -0.072061    -0.241744     0.018936
    Matched_48h_95pct_UnkAsAF_PtGroupedCV      G_E_plus_LongW_Density         0.605536       0.023230    -0.048995     0.142731
    Matched_48h_95pct_UnkAsAF_PtGroupedCV H_E_plus_Multiscale_Density         0.607039       0.024732    -0.069821     0.145661
Matched_48h_95pct_AgreeBridge_PtGroupedCV     A_Short6h_BurdenDensity         0.332794            NaN          NaN          NaN
Matched_48h_95pct_AgreeBridge_PtGroupedCV       B_LongW_BurdenDensity         0.560760       0.227966     0.036568     0.374206
Matched_48h_95pct_AgreeBridge_PtGroupedCV               E_ConvPers_A5         0.450552            NaN          NaN          NaN
Matched_48h_95pct_AgreeBridge_PtGroupedCV    F_E_plus_Short6h_Density         0.431631      -0.018920    -0.118601     0.096487
Matched_48h_95pct_AgreeBridge_PtGroupedCV      G_E_plus_LongW_Density         0.518367       0.067816    -0.027469     0.246944
Matched_48h_95pct_AgreeBridge_PtGroupedCV H_E_plus_Multiscale_Density         0.535297       0.084746    -0.031002     0.283881
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV     A_Short6h_BurdenDensity         0.328707            NaN          NaN          NaN
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV       B_LongW_BurdenDensity         0.510647       0.181940    -0.002376     0.435931
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV               E_ConvPers_A5         0.374641            NaN          NaN          NaN
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV    F_E_plus_Short6h_Density         0.333954      -0.040688    -0.093521     0.020106
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV      G_E_plus_LongW_Density         0.473571       0.098929     0.028201     0.299410
 Matched_48h_95pct_ZenodoOnly_PtGroupedCV H_E_plus_Multiscale_Density         0.524560       0.149919     0.022874     0.411593
                  Matched_24h_100pct_LOCO     A_Short6h_BurdenDensity         0.521645            NaN          NaN          NaN
                  Matched_24h_100pct_LOCO       B_LongW_BurdenDensity         0.505043      -0.016602    -0.144612     0.186629
                  Matched_24h_100pct_LOCO               E_ConvPers_A5         0.459242            NaN          NaN          NaN
                  Matched_24h_100pct_LOCO    F_E_plus_Short6h_Density         0.515087       0.055844    -0.006159     0.093242
                  Matched_24h_100pct_LOCO      G_E_plus_LongW_Density         0.570671       0.111429     0.032251     0.203707
                  Matched_24h_100pct_LOCO H_E_plus_Multiscale_Density         0.508074       0.048831     0.011519     0.217890
       Matched_72h_95pct_ZenodoInternalCV     A_Short6h_BurdenDensity         0.379437            NaN          NaN          NaN
       Matched_72h_95pct_ZenodoInternalCV       B_LongW_BurdenDensity         0.608043       0.228606    -0.076226     0.524002
       Matched_72h_95pct_ZenodoInternalCV               E_ConvPers_A5         0.417349            NaN          NaN          NaN
       Matched_72h_95pct_ZenodoInternalCV    F_E_plus_Short6h_Density         0.409083      -0.008266    -0.142136     0.061510
       Matched_72h_95pct_ZenodoInternalCV      G_E_plus_LongW_Density         0.405836      -0.011514    -0.121760     0.051530
       Matched_72h_95pct_ZenodoInternalCV H_E_plus_Multiscale_Density         0.445116       0.027767    -0.084214     0.131334
    4Cohort_Strict6h_LOCO_MultiscaleAvail     A_Short6h_BurdenDensity         0.657765            NaN          NaN          NaN
    4Cohort_Strict6h_LOCO_MultiscaleAvail       B_LongW_BurdenDensity         0.502229      -0.155536    -0.507085    -0.351218
    4Cohort_Strict6h_LOCO_MultiscaleAvail               E_ConvPers_A5         0.730009            NaN          NaN          NaN
    4Cohort_Strict6h_LOCO_MultiscaleAvail    F_E_plus_Short6h_Density         0.724327      -0.005682    -0.017370     0.007808
    4Cohort_Strict6h_LOCO_MultiscaleAvail      G_E_plus_LongW_Density         0.736005       0.005997    -0.015588     0.015613
    4Cohort_Strict6h_LOCO_MultiscaleAvail H_E_plus_Multiscale_Density         0.721953      -0.008056    -0.017237     0.004119
```
