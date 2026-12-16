# High-Contributing Patient Leave-Out Influence Report

Evaluates stability of `24h (100pct)` and `48h (95pct)` burden-adjusted Cox HRs and `M03` `A5 + D_long` predictive AUROC deltas when excluding top 1, 2, and 3 highest-contributing patients.

```
    window  dropped_top_k                         dropped_patients  n_episodes  n_patients  n_events  hr_d10_burden_adj    ci_lo    ci_hi    p_cox  m03_a5_auroc  m03_a5_plus_dlong_auroc  delta_auroc
24h_100pct              0                                     NONE          68          19        64           1.019965 0.942981 1.103233 0.621510      0.645604                 0.522436    -0.123168
24h_100pct              1                               ZENODO:026          54          18        50           1.016821 0.897301 1.152261 0.793734      0.658571                 0.722857     0.064286
24h_100pct              2                    ZENODO:013|ZENODO:026          45          17        41           0.983427 0.842914 1.147364 0.831758      0.455487                 0.602484     0.146998
24h_100pct              3 IRIDIA:patient_101|ZENODO:013|ZENODO:026          39          16        35           0.974331 0.834666 1.137365 0.741831      0.351801                 0.393352     0.041551
 48h_95pct              0                                     NONE         162          33       138           0.884242 0.809826 0.965496 0.006091      0.680052                 0.709471     0.029420
 48h_95pct              1                               ZENODO:026         124          32       101           0.873191 0.775441 0.983263 0.025178      0.706666                 0.719645     0.012979
 48h_95pct              2                    ZENODO:026|ZENODO:033         106          31        85           0.873558 0.753656 1.012536 0.072715      0.590670                 0.610836     0.020166
 48h_95pct              3         ZENODO:015|ZENODO:026|ZENODO:033          90          30        69           0.968203 0.873399 1.073298 0.538816      0.708032                 0.701381    -0.006651
```
