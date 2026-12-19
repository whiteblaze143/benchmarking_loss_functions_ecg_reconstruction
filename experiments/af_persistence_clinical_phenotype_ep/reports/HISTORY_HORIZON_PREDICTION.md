# Prior-history prediction across horizons

For the six-minute landmark, an exploratory M03 analysis compared a history-depth model with a model adding prior termination counts and a training-derived smoothed prior outcome probability. Prior outcome availability was reconstructed separately for each target horizon, from 5 minutes to 24 hours; the 60-minute history was not reused for the other horizons. Each held-out cohort was predicted by models trained on the other cohorts. Censoring weights and outcome labels were calculated for the specified horizon within the held-out cohort.

| Subsequent termination horizon | Cohort-average AUROC difference (95% interval) |
| --- | ---: |
| 5 min | +0.010 (−0.016 to +0.032) |
| 15 min | +0.004 (−0.021 to +0.023) |
| 30 min | +0.003 (−0.019 to +0.027) |
| 60 min | +0.029 (+0.002 to +0.050) |
| 2 h | +0.009 (−0.014 to +0.030) |
| 4 h | +0.011 (−0.014 to +0.034) |
| 6 h | −0.004 (−0.023 to +0.016) |
| 12 h | Not defined for all cohorts |
| 24 h | Not defined for all cohorts |

The 60-minute result matches the existing replay within 1e-10. At 12 and 24 hours, at least one held-out cohort has no known controls; no partial-cohort average substitutes for the four-cohort result. The aggregate CSV reports cohort-specific episode and patient counts, cases, controls, AUROC, Brier score and status. Intervals resample patients within cohorts, recompute censoring weights and condition on the original held-out predictions. Each interval used at least 2,198 of 2,200 draws. All intervals except the 60-minute fixed-prediction interval include zero. A separate 60-minute patient-refit interval also includes zero (see `HISTORY_DEPTH_COMPARISON.md`). Sparse cases or controls can make estimable results unstable, and patients contribute repeated episodes. The different horizons have different outcome definitions and cannot be interpreted as independent experiments. Clinical transportability, model-refitting uncertainty at these horizons, and independent Zenodo annotation verification remain outstanding.

A synthetic prediction-integrity test checks that the requested 5- and 15-minute horizons set the corresponding model time bins and that changing held-out outcomes and follow-up times does not change predictions. The shared model implementation estimates the empirical-Bayes prior from training rows and applies it to each held-out cohort. These checks do not validate every horizon or establish calibration.
