# Prior-history prediction across horizons

For the six-minute landmark, an exploratory M03 analysis compared a history-depth model with a model adding prior termination counts and a training-derived smoothed prior outcome probability. Prior outcome availability was reconstructed separately for each target horizon, from 5 minutes to 24 hours; the 60-minute history was not reused for the other horizons. Each held-out cohort was predicted by models trained on the other cohorts. Censoring weights and outcome labels were calculated for the specified horizon within the held-out cohort.

| Subsequent termination horizon | Cohort-average AUROC difference: prior outcomes added |
| --- | ---: |
| 5 min | +0.010 |
| 15 min | +0.004 |
| 30 min | +0.003 |
| 60 min | +0.029 |
| 2 h | +0.009 |
| 4 h | +0.011 |
| 6 h | −0.004 |
| 12 h | Not defined for all cohorts |
| 24 h | Not defined for all cohorts |

The 60-minute result matches the existing replay within 1e-10. At 12 and 24 hours, at least one held-out cohort has no known controls; no partial-cohort average substitutes for the four-cohort result. The aggregate CSV reports cohort-specific episode and patient counts, cases, controls, AUROC, Brier score and status. These are point estimates with no paired uncertainty intervals at the new horizons. Sparse cases or controls can make estimable results unstable, and patients contribute repeated episodes. The different horizons have different outcome definitions and cannot be interpreted as independent experiments. Clinical transportability, model-refitting uncertainty at these horizons, and independent Zenodo annotation verification remain outstanding.
