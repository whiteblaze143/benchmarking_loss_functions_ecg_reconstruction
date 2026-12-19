# Duration dependence and preceding density

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

Spitaler et al. examined duration-dependent termination of device-detected AF episodes reconstructed using daily pacemaker burden. Their continuity algorithm joined across a calendar boundary only when an adjacent day had at least 1,400 AF minutes; partial-to-partial days and missing dates broke continuity. The complete-episode analysis excluded boundary episodes, and their primary conditional horizon was 24 hours. Patient frailty was incorporated into a Weibull survival model; a shape below one indicates declining hazard with elapsed duration. The clinical ECG investigation here has observed rhythm transition times, a six-minute landmark, a one-hour residual horizon and right censoring, so the analyses address a related but different observable endpoint. The publisher full-text reconstruction, statistical analysis and outcome sections were reviewed; the separately named local PDF was not found. [Spitaler et al.](https://doi.org/10.1016/j.hrthm.2026.10.019)

For each landmark, previous density remains fixed at original onset. Only episodes still observed in AF enter the corresponding risk set.

| population | landmark_min | episodes | patients | events | censored | km_probability | density_05 | density_09 | difference | lo | hi | valid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holter | 6 | 452 | 106 | 314 | 9 | 0.7014 | 0.7404 | 0.6643 | -0.07606 | -0.14 | 0.005396 | 1000 | fit |
| holter | 15 | 272 | 96 | 148 | 7 | 0.5496 | 0.5885 | 0.5173 | -0.07122 | -0.1409 | 0.003702 | 1000 | fit |
| holter | 30 | 196 | 92 | 91 | 5 | 0.4709 | 0.5128 | 0.4446 | -0.06822 | -0.1512 | 0.02019 | 1000 | fit |
| holter | 60 | 135 | 79 | 48 | 3 | 0.3602 | 0.4089 | 0.3317 | -0.07728 | -0.17 | 0.009539 | 1000 | fit |
| holter | 120 | 84 | 62 | 32 | 3 | 0.386 | 0.455 | 0.361 | -0.09392 | -0.2376 | 0.03147 | 1000 | fit |
| holter | 240 | 31 | 29 | 4 | 0 | 0.129 | 0.1887 | 0.1011 | -0.08757 | -0.3367 | 0.02238 | 1000 | fit |
| holter | 360 | 21 | 21 | 4 | 0 | 0.1905 | — | — | — | — | — | — | unsupported |
| holter | 720 | 5 | 5 | 2 | 0 | 0.4 | — | — | — | — | — | — | unsupported |
| holter | 1440 | 0 | 0 | 0 | 0 | — | — | — | — | — | — | — | unsupported |
| zenodo | 6 | 101 | 11 | 82 | 3 | 0.8334 | 0.9348 | 0.8089 | -0.1259 | -0.2957 | 0.03434 | 1000 | fit |
| zenodo | 15 | 59 | 9 | 44 | 1 | 0.7555 | 0.8793 | 0.7284 | -0.1508 | -0.6354 | 0.06555 | 1000 | fit |
| zenodo | 30 | 35 | 8 | 23 | 1 | 0.6762 | 0.6878 | 0.6633 | -0.02449 | -0.5657 | 0.1419 | 999 | fit |
| zenodo | 60 | 17 | 6 | 9 | 0 | 0.5294 | — | — | — | — | — | — | unsupported |
| zenodo | 120 | 8 | 6 | 3 | 0 | 0.375 | — | — | — | — | — | — | unsupported |
| zenodo | 240 | 4 | 4 | 0 | 0 | 0 | — | — | — | — | — | — | unsupported |
| zenodo | 360 | 3 | 3 | 0 | 0 | 0 | — | — | — | — | — | — | unsupported |
| zenodo | 720 | 1 | 1 | 0 | 0 | 0 | — | — | — | — | — | — | unsupported |
| zenodo | 1440 | 0 | 0 | 0 | 0 | — | — | — | — | — | — | — | unsupported |

The left-truncated shared-gamma Weibull, predictable piecewise exponential duration interaction, fixed-interval logistic model, and time-varying risk-set Cox assess duration dependence and density effect modification. The density-by-elapsed-time Cox interaction was −0.031 (95% CI −0.452 to 0.390) in Holter; the rank-time proportional-hazards test for density had p=0.795. In the frailty model, shape was approximately 0.253, with the frailty estimate near its numerical lower bound. These estimates are descriptive and the model is sensitive to mixture of patients. At late landmarks, the number of one-hour events is sparse; the 240-minute Holter risk set has 31 episodes but only four subsequent-hour terminations. Frailty parameter estimates can be poorly identified near zero; no physiological remodeling can be inferred.

| population | model | feature | estimate | lo | hi | valid | status | episodes | patients | events | controls | censored | observed_terminations | p | periods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holter | left_truncated_shared_gamma_weibull | shape | 0.2533 | 0.1885 | 0.9536 | 498 | True | 452 | 106 | 314 | 129 | 9 | 428 | — | — |
| holter | left_truncated_shared_gamma_weibull | frailty_variance | 0.0003355 | 0.0003355 | 1.045 | 498 | True | 452 | 106 | 314 | 129 | 9 | 428 | — | — |
| holter | left_truncated_shared_gamma_weibull | density_hr | 0.9448 | 0.9018 | 1.189 | 498 | True | 452 | 106 | 314 | 129 | 9 | 428 | — | — |
| holter | left_truncated_shared_gamma_weibull | burden_hr | 0.9891 | 0.9488 | 1.114 | 498 | True | 452 | 106 | 314 | 129 | 9 | 428 | — | — |
| holter | piecewise_exponential_discrete | d10 | -0.06041 | -0.1342 | 0.01343 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.1089 | — |
| holter | piecewise_exponential_discrete | density_time | 0.005036 | -0.07175 | 0.08183 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.8977 | — |
| holter | piecewise_exponential_discrete | elapsed | -3.205 | -4.087 | -2.324 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 1.026e-12 | — |
| holter | piecewise_exponential_discrete | elapsed_sq | 0.8685 | 0.6056 | 1.131 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 9.49e-11 | — |
| zenodo | left_truncated_shared_gamma_weibull | shape | 1.159 | 0.6046 | 2.653 | 500 | True | 101 | 11 | 82 | 16 | 3 | 98 | — | — |
| zenodo | left_truncated_shared_gamma_weibull | frailty_variance | 0.9083 | 0.001023 | 4.121 | 500 | True | 101 | 11 | 82 | 16 | 3 | 98 | — | — |
| zenodo | left_truncated_shared_gamma_weibull | density_hr | 1.135 | 0.6212 | 1.214 | 500 | True | 101 | 11 | 82 | 16 | 3 | 98 | — | — |
| zenodo | left_truncated_shared_gamma_weibull | burden_hr | 1.368 | 1.046 | 2.235 | 500 | True | 101 | 11 | 82 | 16 | 3 | 98 | — | — |
| zenodo | piecewise_exponential_discrete | d10 | -0.1287 | -0.367 | 0.1097 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.2901 | — |
| zenodo | piecewise_exponential_discrete | density_time | -0.02 | -0.3066 | 0.2666 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.8912 | — |
| zenodo | piecewise_exponential_discrete | elapsed | -2.45 | -5.519 | 0.6197 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.1177 | — |
| zenodo | piecewise_exponential_discrete | elapsed_sq | 0.5935 | -0.1385 | 1.326 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.112 | — |
| holter | predictable_time_varying_cox | d10 | -0.04508 | -0.2013 | 0.1112 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.5718 | — |
| holter | predictable_time_varying_cox | density_elapsed | -0.03079 | -0.4517 | 0.3901 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.886 | — |
| zenodo | predictable_time_varying_cox | d10 | -0.125 | -1.563 | 1.313 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.8648 | — |
| zenodo | predictable_time_varying_cox | density_elapsed | -0.002088 | -5.922 | 5.918 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.9994 | — |
| holter | discrete_logit_fixed_5min_through_240 | d10 | -0.08865 | -0.1754 | -0.001855 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.0453 | 5003 |
| holter | discrete_logit_fixed_5min_through_240 | density_elapsed | 0.07306 | -0.05631 | 0.2024 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 0.2683 | 5003 |
| holter | discrete_logit_fixed_5min_through_240 | elapsed | -5.505 | -6.975 | -4.035 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 2.137e-13 | 5003 |
| holter | discrete_logit_fixed_5min_through_240 | elapsed_squared | 2.267 | 1.677 | 2.857 | — | — | 452 | 106 | 314 | 129 | 9 | 428 | 4.878e-14 | 5003 |
| zenodo | discrete_logit_fixed_5min_through_240 | d10 | -0.1612 | -0.4608 | 0.1383 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.2915 | 733 |
| zenodo | discrete_logit_fixed_5min_through_240 | density_elapsed | 0.05336 | -0.2555 | 0.3622 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.7349 | 733 |
| zenodo | discrete_logit_fixed_5min_through_240 | elapsed | -2.734 | -6.586 | 1.118 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.1643 | 733 |
| zenodo | discrete_logit_fixed_5min_through_240 | elapsed_squared | 0.3065 | -0.7372 | 1.35 | — | — | 101 | 11 | 82 | 16 | 3 | 98 | 0.5649 | 733 |

[Landmark curves](../figures/FIG7_DYNAMIC_TERMINATION_PROBABILITY.pdf). [Aggregated Schoenfeld residuals](../figures/FIG_S4_PROPORTIONAL_HAZARDS.pdf) and [rank-time tests](../results/density_ph_diagnostics.csv). The prior risk-set Cox diagnostics are also available [here](../../spitaler_aligned_af_entrenchment/results/corrected_riskset_tv_cox.csv).
