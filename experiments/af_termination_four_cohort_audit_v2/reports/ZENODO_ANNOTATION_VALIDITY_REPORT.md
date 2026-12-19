# Priority 1 — Zenodo v6 Annotation Provenance & Sensitivity Audit

- **Provenance Status:** The AF-label polarity `0 = non-AF, 1 = AF` (`AF_annotation`) is empirically confirmed. Forty strips were exported previously and **64 expanded blinded strips** across all **16 eligible Zenodo patients** are prepared in `manifests/zenodo_adjudication_template.csv` (images stored strictly locally outside Git); **zero clinician/EP reviews of that expanded sample have occurred** (`PENDING_EXPERT_EP_REVIEW`). This pending review is separate from the confirmed 0/1 polarity.
- **Exclusion Sensitivity (Corrected IPCW):**
```
                                    sensitivity              model                 arm  n_episodes  n_patients  n_events_60m  auroc_corrected  brier_std_corrected  brier_norm_corrected
                             Full_Strict_Zenodo M17_LogisticHazard      A3_ConvHistory         116          16            84         0.738603             0.174958              0.174958
                             Full_Strict_Zenodo M17_LogisticHazard A5_ConvHistory_Pers         116          16            84         0.774240             0.146409              0.146409
                             Full_Strict_Zenodo M17_LogisticHazard     A6_Pers_Density         116          16            84         0.744296             0.152149              0.152149
                             Full_Strict_Zenodo    M23_SurvivalPFN      A3_ConvHistory         116          16            84         0.719706             0.174109              0.174109
                             Full_Strict_Zenodo    M23_SurvivalPFN A5_ConvHistory_Pers         116          16            84         0.805692             0.146190              0.146190
                             Full_Strict_Zenodo    M23_SurvivalPFN     A6_Pers_Density         116          16            84         0.787919             0.143751              0.143751
Exclude_ShortRecency_lt30s_AmbiguousTransitions M17_LogisticHazard      A3_ConvHistory          74          15            52         0.800733             0.158141              0.158141
Exclude_ShortRecency_lt30s_AmbiguousTransitions M17_LogisticHazard A5_ConvHistory_Pers          74          15            52         0.856869             0.127250              0.127250
Exclude_ShortRecency_lt30s_AmbiguousTransitions M17_LogisticHazard     A6_Pers_Density          74          15            52         0.822087             0.134474              0.134474
Exclude_ShortRecency_lt30s_AmbiguousTransitions    M23_SurvivalPFN      A3_ConvHistory          74          15            52         0.816444             0.174086              0.174086
Exclude_ShortRecency_lt30s_AmbiguousTransitions    M23_SurvivalPFN A5_ConvHistory_Pers          74          15            52         0.876145             0.137793              0.137793
Exclude_ShortRecency_lt30s_AmbiguousTransitions    M23_SurvivalPFN     A6_Pers_Density          74          15            52         0.873265             0.133124              0.133124
              Exclude_Top1_HighLeverage_Patient M17_LogisticHazard      A3_ConvHistory          71          15            48         0.879108             0.136987              0.136987
              Exclude_Top1_HighLeverage_Patient M17_LogisticHazard A5_ConvHistory_Pers          71          15            48         0.877935             0.131315              0.131315
              Exclude_Top1_HighLeverage_Patient M17_LogisticHazard     A6_Pers_Density          71          15            48         0.872826             0.135912              0.135912
              Exclude_Top1_HighLeverage_Patient    M23_SurvivalPFN      A3_ConvHistory          71          15            48         0.879949             0.146568              0.146568
              Exclude_Top1_HighLeverage_Patient    M23_SurvivalPFN A5_ConvHistory_Pers          71          15            48         0.915439             0.132389              0.132389
              Exclude_Top1_HighLeverage_Patient    M23_SurvivalPFN     A6_Pers_Density          71          15            48         0.908194             0.132039              0.132039
             Exclude_Top2_HighLeverage_Patients M17_LogisticHazard      A3_ConvHistory          54          14            31         0.837498             0.178194              0.178194
             Exclude_Top2_HighLeverage_Patients M17_LogisticHazard A5_ConvHistory_Pers          54          14            31         0.821324             0.171297              0.171297
             Exclude_Top2_HighLeverage_Patients M17_LogisticHazard     A6_Pers_Density          54          14            31         0.819807             0.178198              0.178198
             Exclude_Top2_HighLeverage_Patients    M23_SurvivalPFN      A3_ConvHistory          54          14            31         0.865930             0.153025              0.153025
             Exclude_Top2_HighLeverage_Patients    M23_SurvivalPFN A5_ConvHistory_Pers          54          14            31         0.880760             0.151795              0.151795
             Exclude_Top2_HighLeverage_Patients    M23_SurvivalPFN     A6_Pers_Density          54          14            31         0.874375             0.152382              0.152382
```
