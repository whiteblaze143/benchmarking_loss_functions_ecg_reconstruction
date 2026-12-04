# Timing and duration of prior AF episodes

The earlier lookback comparison gave each model one summary window at a time. This comparison gives the model timing information within the same six-hour history. It uses all 3,055 episodes from 134 patients with defined six-hour density. Shorter windows with zero AF contribute a burden of zero.

The outcome is whether the annotated AF episode ends within an hour of onset. The comparator uses total six-hour burden, episode count, and time since the previous episode ended. The timing model replaces total burden with burden in three non-overlapping bands before onset (0–1, 1–3, and 3–6 hours). The duration model adds the proportion of prior AF in the longest episode and the log of one plus median episode duration. The combined model includes both feature groups. We then add density to the combined model to test whether it still improves predictions after accounting for those details.

We hold out each cohort in turn and use the same inverse probability of censoring weights as in the previous comparisons. Paired 95% intervals use 500 patient bootstrap draws, resampling within cohorts in both training and testing and refitting the weights and models. These are exploratory comparisons on the same cohorts used in earlier analyses.

## Results

Change in AUC with paired 95% refit intervals.

| Comparison | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| Split burden by time | -0.025 (-0.154 to +0.066) | +0.002 (-0.015 to +0.011) | -0.005 (-0.054 to +0.030) |
| Add prior episode lengths | +0.048 (-0.021 to +0.128) | -0.026 (-0.125 to +0.008) | +0.014 (-0.097 to +0.054) |
| Add both to history | +0.035 (-0.159 to +0.111) | -0.032 (-0.135 to +0.008) | +0.003 (-0.105 to +0.052) |
| Add density after both | -0.082 (-0.116 to +0.039) | +0.008 (-0.066 to +0.047) | -0.047 (-0.114 to +0.001) |

All 21 AUC and 21 Brier score intervals included zero. The episode length terms gave the largest AUC gain in IRIDIA-AF and lowered its Brier score by 0.015 (95% CI for the change −0.035 to +0.002). That pattern did not repeat in LTAFDB. Adding density after both feature groups decreased the AUC point estimate in IRIDIA-AF and SHDB. These comparisons provide little evidence that the extra rhythm history features improve one-hour prediction across cohorts.

[Executable analysis](../ambulatory_history_structure_ablation.py) · [Full results](../tables/ambulatory_history_structure_ablation.csv)

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

[Full metrics, both model scores, paired changes and 95% intervals](../tables/ambulatory_history_structure_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| history and density vs history alone | None | None |
| time-banded burden vs history alone | None | None |
| prior episode lengths vs history alone | None | None |
| timing and lengths vs history alone | None | None |
| timing and lengths vs time-banded burden | None | None |
| timing and lengths vs prior episode lengths | None | None |
| timing, lengths and density vs timing and lengths | None | ap termination (SHDB) |

Paired changes for **timing, lengths and density** versus **timing and lengths** (95% intervals).

| Metric | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| AUC | -0.08177 (-0.11645 to +0.03885) | +0.00752 (-0.06558 to +0.04727) | -0.04698 (-0.11447 to +0.00068) |
| brier | +0.00303 (-0.00570 to +0.01844) | -0.00005 (-0.00035 to +0.00125) | +0.00098 (-0.00389 to +0.00948) |
| log loss | +0.01872 (-0.03059 to +0.09127) | -0.00070 (-0.00414 to +0.00768) | +0.01139 (-0.00496 to +0.05155) |
| ap termination | -0.02184 (-0.05113 to +0.07002) | +0.00038 (-0.00589 to +0.00330) | -0.01105 (-0.02801 to -0.00048) |
| ap persistence | -0.06218 (-0.10734 to +0.02868) | +0.00372 (-0.03361 to +0.02366) | +0.01190 (-0.05602 to +0.08393) |
| abs calibration error | -0.01032 (-0.02966 to +0.00335) | -0.00001 (-0.00332 to +0.00801) | +0.00114 (-0.01080 to +0.02081) |
| ECE 5 | -0.00896 (-0.02353 to +0.03956) | -0.00058 (-0.00323 to +0.00763) | +0.00114 (-0.01479 to +0.02439) |
| accuracy | +0.00026 (-0.03807 to +0.02049) | +0.00000 (-0.00224 to +0.00130) | +0.00544 (-0.01016 to +0.01703) |
| balanced accuracy | +0.00607 (-0.02774 to +0.03802) | +0.00000 (-0.01595 to +0.01693) | +0.04545 (-0.04683 to +0.08436) |
| sensitivity | -0.01059 (-0.06122 to +0.00000) | +0.00000 (-0.00263 to +0.00108) | +0.00000 (-0.01370 to +0.01300) |
| specificity | +0.02273 (+0.00000 to +0.10204) | +0.00000 (-0.03234 to +0.03619) | +0.09091 (-0.09847 to +0.16505) |
| PPV | +0.00270 (-0.01305 to +0.01808) | +0.00000 (-0.00082 to +0.00084) | +0.00529 (-0.00591 to +0.01318) |
| NPV | NA | +0.00000 (interval NA) | +0.15000 (-0.15985 to +0.45909) |
| MCC | NA | +0.00000 (interval NA) | +0.12023 (-0.10495 to +0.24444) |
