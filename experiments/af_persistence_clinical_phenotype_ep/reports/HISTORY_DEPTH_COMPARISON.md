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

The analysis compares models using observed historical outcomes and does not establish a causal contribution of prior termination behavior. Model-refitting uncertainty, a depth-matched negative control, and clinical, medication and ECG extensions remain pending. The history counts use the expanded source reconstruction, whose differences from the locked history have been documented separately.
