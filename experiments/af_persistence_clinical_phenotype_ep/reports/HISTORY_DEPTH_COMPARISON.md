# Prior termination outcomes beyond history depth

The analysis uses the same 734 six-minute-landmark episodes from 217 patients in all arms. The conventional history includes six-hour burden, AF run characteristics, previous duration and prior AF availability. The next arms add observed recording duration, the number of prior known-onset episodes observed beyond six minutes, and the number of resolved prior 60-minute outcomes. The final arm adds the number of prior terminations and a smoothed prior termination probability.

Prior eligible episodes are counted using only time observed by the current episode's six-minute landmark. The current episode is excluded. The smoothed probability uses a population prior estimated within each model's training data. The count is episode-weighted in the inherited estimator.

| Model | Validation | AUROC before prior outcome values | AUROC after prior outcome values | Difference, 95% interval | Brier difference, 95% interval |
| --- | --- | ---: | ---: | --- | --- |
| M03 | Held-out cohort | 0.706 | 0.734 | +0.029 (0.002 to 0.050) | −0.017 (−0.025 to −0.008) |
| M17 | Held-out cohort | 0.711 | 0.723 | +0.012 (−0.016 to 0.043) | −0.019 (−0.037 to −0.008) |
| M03 | Internal patient-grouped CV | 0.791 | 0.806 | +0.015 (−0.002 to 0.032) | −0.006 (−0.015 to 0.001) |
| M17 | Internal patient-grouped CV | 0.798 | 0.808 | +0.010 (−0.003 to 0.025) | −0.004 (−0.014 to 0.004) |

A lower Brier score indicates better accuracy. Held-out cohort performance uses an equal-cohort average. Internal validation pools episodes. Each paired interval uses 2,200 patient bootstrap draws and fixed held-out predictions. The conventional held-out cohort AUROCs reproduce the frozen parent values.

The analysis compares models using observed historical outcomes and does not establish a causal contribution of prior termination behavior. A chronological patient-level negative control and clinical, medication and ECG extensions remain pending. A model-refitting sensitivity for M03 is reported below. The history counts use the expanded source reconstruction, whose differences from the locked history have been documented separately.

## Depth-matched negative control

The control shuffled prior termination counts among episodes with the same cohort and number of resolved prior outcomes. Each training and test partition was shuffled separately, and each model and training-only smoothed prior was refit. Counts of resolved outcomes and current outcomes were preserved. Fifty shuffles were evaluated for each model and validation scheme.

For held-out cohorts, the observed M03 AUROC increment was +0.029. The shuffled increments ranged from −0.021 to −0.001, with a median of −0.008. For M17, the observed increment was +0.012 and the shuffled increments ranged from −0.024 to −0.005, with a median of −0.017. Internal-validation results are in the accompanying CSV.

The control breaks the relationship between an episode's prior outcome count and its own history while retaining measured history depth. Shuffling individual episode counts can create sequences that would not occur in a patient's chronological history. These are descriptive negative-control comparisons, not causal estimates or a calibrated permutation test.

## Patient bootstrap with model refitting

For each model, patients were resampled within each cohort and both T3 and T4 models were refit for each held-out cohort in every draw. The M03 cohort-averaged AUROC increment was +0.0287, with a 95% interval of −0.0087 to +0.0791 across 399 valid draws. For M17, the increment was +0.0116, with a 95% interval of −0.0149 to +0.0593 across 399 valid draws. Both intervals include zero and are wider than their corresponding fixed-prediction intervals. These refitting sensitivities do not resolve annotation uncertainty or establish causation.
