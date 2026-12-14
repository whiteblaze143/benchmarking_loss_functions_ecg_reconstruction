# Statistical & Methodological Limitations (Frozen Submission Package)

## ENTRENCH-AF (Priority 1)
1. **Window Completeness:** 100 of 383 recording windows are shorter than 24h (`86,003.94s` min); 284 of 383 contain some unknown rhythm time. Say *"recording windows of up to 24 hours"*.
2. **Discordance Provenance:** Only 5 of 25 discordant 6h windows are entirely unknown-free; results describe annotated episodes, not proven physiological terminations.
3. **Frailty Identifiability:** 83.8% of patients in the pooled reconstruction analysis have only 1 reconstructed episode.
4. **Common-Duration Sensitivity:** When imposing a common 6-minute minimum duration, the paired Weibull shape difference attenuates to `+0.162` (95% CI `-0.016 to +0.393`, crossing zero) and **must remain in the abstract**.
5. **External Scope:** Holter comparison is a methodological analogy, not a direct validation of pacemaker studies or clinical treatment thresholds.

## DENSITY-AF + PERSIST-AF (Priority 2)
1. **Retrospective vs Prospective Reference:** Between-patient density associations (`HR 0.844`) use retrospective patient means; strictly past-only transition contrasts (`Model C`) cross zero (`boot CI [-0.255, +0.095]`).
2. **Cohort Sensitivity:** Within-patient density association (`HR 1.076`) disappears when LTAFDB is excluded (`HR 0.999`) or under 60s bridging (`HR 1.011`), and attenuates under conventional history adjustment.
3. **Comparator Equivalence:** Adaptive Gamma-frailty (`AUROC 0.7140`) improves over matched prior-only (`0.6291`) and ordinary survival (`0.6687`), but does **not** establish superiority over LightGBM (`0.701`), SurvivalPFN (`0.699`), or Compact GRU (`0.702`).
4. **Denominator Precision:** Fixed-target learning curve has `250` eligible target episodes (`244` positively weighted) across `29` patients; intervals use fixed-prediction bootstrap.
5. **Endpoint Semantics:** Endpoints are annotated AF-to-non-AF transitions, not confirmed spontaneous sinus conversion; no prospective clinical outcomes (stroke, hospitalization, ablation recurrence) exist.
