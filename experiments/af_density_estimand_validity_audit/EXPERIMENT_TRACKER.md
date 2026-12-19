# Execution tracker

Baseline `bbb9a2a3`, isolated branch `feat/af-density-estimand-validity-audit`. Existing analyses and patient data are preserved. This is an exploratory study; the full desired investigation is not yet finished.

| Priority | Status | Evidence and remaining work |
|---|---|---|
| 0. Annotation | Partial | Holter stage-one and beat interval concordance, precedence, boundary comparison, and independent LTAFDB markers checked. Complete source-to-raw-parser review, including independent Vilnius signal-quality verification, remains. |
| 1. Sustained endpoint | Complete for frozen histories | Original index/history fixed, 0/10/30/60/120/300-second confirmation with patient bootstrap; historical-only and whole-trajectory segmentation are available in prior work but have not been re-estimated as part of this endpoint analysis. |
| 2. Landmark | Partial | Onset to 60-minute risk sets and both fixed-onset and landmark-relative horizons; patient-bootstrap association. Matched-landmark held-out prediction and standardized probabilities remain. |
| 3. Density | Partial | Independent numerical and analytical calculations; gap-duration-constrained AF bridging. Broader signal-quality and irregular unknown-window density validation remains. |
| 4. Historical windows | Partial | Matched 0.5/1/2/3/4/6/12/24/48h, comparable burden/history, multiple-run and prediction tables from prior work; selected sustained endpoint comparison. Full standardized probability and held-out prediction comparisons under every new specification remain. |
| 5. Selection | Partial | No AF, single-run and multiple-run populations, two-part and flexible burden models. Full complete-boundary and recency-weighted sensitivity remains. |
| 6. Absolute probability | Partial | Full fit, restricted standardization, restricted refit, rechecked coarse support, observed burden/density strata; previous work includes fixed-horizon and discrete-time analyses. Full multidimensional empirical overlap and matched patient comparisons remain. |
| 7. Within/between and duration | Partial | Summarized locked Cox decomposition, patient-weighting and shared-frailty/Weibull analyses from baseline. A complete new validated-endpoint refit, density-by-time interaction and directly matched within-person analysis remain. |
| 8. Prior history | Partial | Expanded past-only history, held-out model and calibration comparisons, density increments and fixed-prediction patient bootstrap. Expanded-history SurvivalPFN, full training-refit uncertainty and all prespecified comparisons remain. |
| 9. Simulation | Partial | 100 null and 100 positive simulations, with realistic heterogeneity and long gaps. Summary across datasets; patient-bootstrap uncertainty and calibrated observed-distribution matching remain. The simulation does not reproduce the observed no-prior-AF direction. |
| Deliverables | Drafted | Consolidated clinical report, evidence matrix, HRS abstract and figure, Dr. Tang response, aggregate CSVs, tests and provenance. Investigator review and exact portal cutoff still needed before submission. |

Patient-level records and predictions are not committed. Scientific uncertainty and unfinished analyses must not be treated as completed confirmatory evidence.
