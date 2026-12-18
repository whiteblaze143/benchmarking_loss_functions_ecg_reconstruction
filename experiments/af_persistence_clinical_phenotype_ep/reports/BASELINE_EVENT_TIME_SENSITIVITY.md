# Time from baseline to target episode

The elapsed time is the target AF onset minus the end of the first 24-, 48-, or 72-hour baseline. Targets are matched across fixed and rolling burden/density measurements, use at least 95% known rhythm coverage, and must persist past the six-minute landmark. First 6-, 12-, and 24-hour bands overlap; 24–48 hours and beyond 48 hours are separate. They partition the sample together with the first 24 hours. A patient can contribute episodes to multiple bands.

For each baseline length, three models were fit on all eligible episodes using five patient-grouped folds: fixed baseline burden and density (B03); same-length rolling burden and density ending at onset (B16); and both fixed and rolling burden and density. Performance is then evaluated within each time band using held-out predictions and band-specific censoring weights. These are internal, pooled-episode results, not separate prospective validations. They do not measure the predictive effect of a specific baseline-to-recent deviation. All bands and their denominators are in [the aggregate table](../results/baseline_event_time_sensitivity.csv).

| Baseline | Time after baseline | Episodes / patients | Known 60-minute terminations / nonterminations | Fixed / rolling AUROC |
| --- | --- | ---: | ---: | ---: |
| 24 h | First 24 h | 44 / 18 | 21 / 21 | 0.540 / 0.474 |
| 24 h | Beyond 48 h | 74 / 10 | 50 / 18 | 0.572 / 0.622 |
| 48 h | First 12 h | 26 / 12 | 14 / 11 | 0.733 / 0.616 |
| 48 h | First 24 h | 39 / 16 | 23 / 15 | 0.790 / 0.687 |
| 48 h | 24–48 h | 30 / 13 | 18 / 11 | 0.806 / 0.768 |
| 72 h | First 24 h | 32 / 15 | 18 / 13 | 0.759 / 0.752 |

Scores are suppressed when a band has fewer than 10 patients, fewer than 10 known terminations, or fewer than 10 known nonterminations. This prespecified reporting threshold avoids presenting the sparsest results but does not make the remaining estimates precise. For example, 48-hour baseline episodes beyond 48 hours came from nine patients in a single cohort, so no score is reported. The first six hours after each baseline failed the support threshold. Early-censored episodes and the combined fixed-plus-rolling model are included in the CSV.

Paired patient-cluster bootstrap intervals are reported in [the contrasts table](../results/baseline_event_time_contrasts.csv). They resample whole patient clusters within each band, use the same draws for both models and recompute censoring weights, while holding the original held-out predictions fixed. Each interval has at least 2,192 valid draws out of 2,200. For rolling minus fixed AUROC, all six supported bands have intervals that include zero; for example, the 48-hour baseline and first 24 hours after baseline give −0.103 (95% interval −0.397 to +0.066). Differences in patient composition, censoring and the small samples prevent a reliable conclusion about decay of baseline information. The continuous elapsed-time and recent-deviation models below are exploratory. Model-refitting uncertainty and independent validation are needed before drawing a time-decay conclusion. The Zenodo AF-label polarity is confirmed; boundary timing and rhythm-taxonomy review remain separate limitations.

## Continuous elapsed time and recent deviation

A fixed model with baseline burden and density plus log(1 + elapsed days) was compared with the same model plus the product of baseline density and log elapsed time. Separately, fixed baseline burden and density were compared with a model adding rolling-minus-baseline burden and density. These features are available by the target onset. The deviation representation contains the same raw information as fixed and rolling measures, but regularization and feature scaling can make fitted predictions differ. Each comparison uses the same patient-grouped folds and target episodes within its baseline length.

| Baseline | Episodes / patients | Interaction: AUROC difference (95% interval) | Recent deviations: AUROC difference (95% interval) |
| --- | ---: | ---: | ---: |
| 24 h | 150 / 24 | +0.027 (−0.020 to +0.112) | −0.014 (−0.109 to +0.066) |
| 48 h | 124 / 25 | −0.018 (−0.117 to +0.020) | −0.042 (−0.147 to +0.057) |
| 72 h | 90 / 20 | −0.033 (−0.074 to +0.007) | −0.059 (−0.142 to +0.018) |

The interaction contrast adds the interaction to a model that already includes elapsed time; the deviation contrast adds both deviations to the fixed model. AUROC intervals include zero in all comparisons. At 72 hours, the interaction model's Brier score increased by 0.013 (95% interval +0.005 to +0.024), an exploratory internal result from 20 patients. All intervals use 2,200 patient-cluster bootstrap draws conditional on fixed held-out predictions, not model refitting. The small samples, overlap among episodes from the same patient, and differing target populations across windows preclude a reliable assessment of how baseline information changes over time. [Full model scores](../results/baseline_time_models.csv) and [paired contrasts](../results/baseline_time_model_contrasts.csv) include Brier results.
