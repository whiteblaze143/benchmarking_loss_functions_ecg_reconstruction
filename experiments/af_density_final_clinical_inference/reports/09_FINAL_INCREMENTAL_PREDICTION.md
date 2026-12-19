# Final incremental prediction

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

M03 regularized discrete logistic survival and M17 LogisticHazard use the prior fixed feature definitions and training settings. P0 uses the training-population Kaplan–Meier estimate; P1 burden, P2 burden plus density, P3 burden and conventional history, P4 P3 plus density, P5 P3 plus prior termination outcomes, P6 P5 plus density, P7 exact previous duration and its availability, P8 P7 plus individual history. Zero burden indicates undefined density in the strict sample; no outcomes determine imputation. Patient-disjoint Holter leave-one-cohort-out and external Vilnius validation use training-only imputation, scaling and empirical Bayes priors. The same patient folds and evaluation episodes are used for each arm. The corrected IPCW evaluates termination probability; fixed-prediction intervals recompute censoring weights in each patient resample.

### Holter (equal-cohort means)

| population | model | arm | auroc | brier | ipcw_absolute_error |
| --- | --- | --- | --- | --- | --- |
| defined | M03_RegDiscreteLogit | P0 | 0.5 | 0.2485 | 0.46 |
| defined | M03_RegDiscreteLogit | P1 | 0.4356 | 0.2478 | 0.4641 |
| defined | M03_RegDiscreteLogit | P2 | 0.542 | 0.2379 | 0.4507 |
| defined | M03_RegDiscreteLogit | P3 | 0.6264 | 0.2038 | 0.3921 |
| defined | M03_RegDiscreteLogit | P4 | 0.6072 | 0.2097 | 0.3889 |
| defined | M03_RegDiscreteLogit | P5 | 0.6358 | 0.2026 | 0.3905 |
| defined | M03_RegDiscreteLogit | P6 | 0.6155 | 0.2074 | 0.3883 |
| defined | M03_RegDiscreteLogit | P7 | 0.6176 | 0.2262 | 0.4278 |
| defined | M03_RegDiscreteLogit | P8 | 0.6721 | 0.1996 | 0.3809 |
| defined | M17_LogisticHazard | P0 | 0.5 | 0.2485 | 0.46 |
| defined | M17_LogisticHazard | P1 | 0.4939 | 0.272 | 0.4716 |
| defined | M17_LogisticHazard | P2 | 0.5201 | 0.2611 | 0.4592 |
| defined | M17_LogisticHazard | P3 | 0.6204 | 0.2124 | 0.3891 |
| defined | M17_LogisticHazard | P4 | 0.6092 | 0.2185 | 0.3816 |
| defined | M17_LogisticHazard | P5 | 0.675 | 0.1981 | 0.3746 |
| defined | M17_LogisticHazard | P6 | 0.664 | 0.2041 | 0.371 |
| defined | M17_LogisticHazard | P7 | 0.623 | 0.2172 | 0.4026 |
| defined | M17_LogisticHazard | P8 | 0.7042 | 0.1922 | 0.3535 |
| eligible | M03_RegDiscreteLogit | P0 | 0.5 | 0.3185 | 0.5471 |
| eligible | M03_RegDiscreteLogit | P1 | 0.5651 | 0.2249 | 0.4466 |
| eligible | M03_RegDiscreteLogit | P2 | 0.6199 | 0.218 | 0.4337 |
| eligible | M03_RegDiscreteLogit | P3 | 0.6769 | 0.1955 | 0.3778 |
| eligible | M03_RegDiscreteLogit | P4 | 0.6588 | 0.2006 | 0.3752 |
| eligible | M03_RegDiscreteLogit | P5 | 0.685 | 0.1922 | 0.3739 |
| eligible | M03_RegDiscreteLogit | P6 | 0.6681 | 0.1965 | 0.3728 |
| eligible | M03_RegDiscreteLogit | P7 | 0.6617 | 0.2178 | 0.4195 |
| eligible | M03_RegDiscreteLogit | P8 | 0.7118 | 0.19 | 0.3663 |
| eligible | M17_LogisticHazard | P0 | 0.5 | 0.3185 | 0.5471 |
| eligible | M17_LogisticHazard | P1 | 0.5881 | 0.2334 | 0.4495 |
| eligible | M17_LogisticHazard | P2 | 0.6195 | 0.2195 | 0.4297 |
| eligible | M17_LogisticHazard | P3 | 0.6613 | 0.2021 | 0.3851 |
| eligible | M17_LogisticHazard | P4 | 0.6179 | 0.2018 | 0.3901 |
| eligible | M17_LogisticHazard | P5 | 0.7142 | 0.189 | 0.3646 |
| eligible | M17_LogisticHazard | P6 | 0.7125 | 0.1873 | 0.3492 |
| eligible | M17_LogisticHazard | P7 | 0.6708 | 0.2038 | 0.4117 |
| eligible | M17_LogisticHazard | P8 | 0.7467 | 0.1779 | 0.3473 |

### Vilnius external

| population | model | arm | episodes | patients | auroc | brier | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eligible | M03_RegDiscreteLogit | P1 | 116 | 16 | 0.7011 | 0.1648 | 0.7104 | 1.475 |
| eligible | M03_RegDiscreteLogit | P2 | 116 | 16 | 0.7416 | 0.1612 | 0.6937 | 1.504 |
| eligible | M03_RegDiscreteLogit | P3 | 116 | 16 | 0.7495 | 0.1614 | 0.6699 | 1.211 |
| eligible | M03_RegDiscreteLogit | P4 | 116 | 16 | 0.7582 | 0.1622 | 0.6756 | 1.175 |
| eligible | M03_RegDiscreteLogit | P5 | 116 | 16 | 0.7541 | 0.154 | 0.5564 | 1.099 |
| eligible | M03_RegDiscreteLogit | P6 | 116 | 16 | 0.7458 | 0.1543 | 0.5011 | 0.9922 |
| eligible | M03_RegDiscreteLogit | P7 | 116 | 16 | 0.7182 | 0.1619 | 0.5122 | 1.088 |
| eligible | M03_RegDiscreteLogit | P8 | 116 | 16 | 0.6713 | 0.1612 | 0.177 | 0.5916 |
| eligible | M03_RegDiscreteLogit | P0 | 116 | 16 | 0.5 | 0.2224 | 0.7851 | — |
| eligible | M17_LogisticHazard | P1 | 116 | 16 | 0.6913 | 0.1681 | 0.6609 | 1.274 |
| eligible | M17_LogisticHazard | P2 | 116 | 16 | 0.7499 | 0.1557 | 0.4449 | 0.9813 |
| eligible | M17_LogisticHazard | P3 | 116 | 16 | 0.7386 | 0.1759 | 0.58 | 0.6298 |
| eligible | M17_LogisticHazard | P4 | 116 | 16 | 0.7488 | 0.1642 | 0.4283 | 0.7213 |
| eligible | M17_LogisticHazard | P5 | 116 | 16 | 0.7738 | 0.147 | -0.04653 | 0.5607 |
| eligible | M17_LogisticHazard | P6 | 116 | 16 | 0.7392 | 0.1523 | 0.1646 | 0.6405 |
| eligible | M17_LogisticHazard | P7 | 116 | 16 | 0.7233 | 0.1508 | 0.4382 | 1.476 |
| eligible | M17_LogisticHazard | P8 | 116 | 16 | 0.7922 | 0.1433 | 0.167 | 0.852 |
| eligible | M17_LogisticHazard | P0 | 116 | 16 | 0.5 | 0.2224 | 0.7851 | — |
| defined | M03_RegDiscreteLogit | P1 | 101 | 11 | 0.4979 | 0.1719 | 0.9516 | -0.2086 |
| defined | M03_RegDiscreteLogit | P2 | 101 | 11 | 0.5675 | 0.1679 | 0.9325 | 0.4638 |
| defined | M03_RegDiscreteLogit | P3 | 101 | 11 | 0.5692 | 0.169 | 0.9297 | 0.5241 |
| defined | M03_RegDiscreteLogit | P4 | 101 | 11 | 0.5983 | 0.1699 | 0.9349 | 0.4681 |
| defined | M03_RegDiscreteLogit | P5 | 101 | 11 | 0.5919 | 0.1624 | 0.8181 | 0.5173 |
| defined | M03_RegDiscreteLogit | P6 | 101 | 11 | 0.5678 | 0.1624 | 0.7594 | 0.372 |
| defined | M03_RegDiscreteLogit | P7 | 101 | 11 | 0.5557 | 0.1559 | 0.7053 | 0.3421 |
| defined | M03_RegDiscreteLogit | P8 | 101 | 11 | 0.449 | 0.1632 | 0.386 | 0.01354 |
| defined | M03_RegDiscreteLogit | P0 | 101 | 11 | 0.5 | 0.1563 | 0.7562 | — |
| defined | M17_LogisticHazard | P1 | 101 | 11 | 0.4813 | 0.175 | 0.8948 | -0.318 |
| defined | M17_LogisticHazard | P2 | 101 | 11 | 0.5813 | 0.1679 | 0.8138 | 0.1669 |
| defined | M17_LogisticHazard | P3 | 101 | 11 | 0.5688 | 0.1791 | 0.8181 | 0.2577 |
| defined | M17_LogisticHazard | P4 | 101 | 11 | 0.5852 | 0.1654 | 0.5833 | 0.2837 |
| defined | M17_LogisticHazard | P5 | 101 | 11 | 0.6023 | 0.1486 | -0.02906 | 0.1749 |
| defined | M17_LogisticHazard | P6 | 101 | 11 | 0.5496 | 0.1481 | -0.01118 | 0.1313 |
| defined | M17_LogisticHazard | P7 | 101 | 11 | 0.5607 | 0.1465 | 0.5957 | 0.5967 |
| defined | M17_LogisticHazard | P8 | 101 | 11 | 0.6836 | 0.1446 | 0.5129 | 0.4939 |
| defined | M17_LogisticHazard | P0 | 101 | 11 | 0.5 | 0.1563 | 0.7562 | — |

### Paired metric differences

| validation | model | bootstrap | contrast | metric | delta | lo | hi | valid | requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P2_minus_P1 | auroc | 0.06957 | -0.08693 | 0.4301 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P2_minus_P1 | brier | -0.004085 | -0.03785 | 0.01259 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P4_minus_P3 | auroc | 0.02907 | -0.025 | 0.06024 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P4_minus_P3 | brier | 0.0009112 | -0.003756 | 0.008474 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P6_minus_P5 | auroc | -0.0241 | -0.08367 | 0.03637 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P6_minus_P5 | brier | -2.574e-05 | -0.005122 | 0.008449 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P5_minus_P3 | auroc | 0.0227 | -0.03596 | 0.05524 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | fixed_prediction | P5_minus_P3 | brier | -0.006557 | -0.01514 | 0.01157 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P2_minus_P1 | auroc | 0.1064 | 0.01109 | 0.1976 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P2_minus_P1 | brier | -0.009969 | -0.01684 | -0.002481 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P4_minus_P3 | auroc | -0.01915 | -0.04773 | 0.01197 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P4_minus_P3 | brier | 0.005892 | -0.0005764 | 0.01304 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P6_minus_P5 | auroc | -0.02035 | -0.04887 | 0.008452 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P6_minus_P5 | brier | 0.004768 | -0.001828 | 0.01211 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P5_minus_P3 | auroc | 0.009473 | -0.02692 | 0.04049 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | fixed_prediction | P5_minus_P3 | brier | -0.001175 | -0.007155 | 0.003441 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P2_minus_P1 | auroc | 0.09995 | -0.04896 | 0.4748 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P2_minus_P1 | brier | -0.007132 | -0.07364 | 0.02536 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P4_minus_P3 | auroc | 0.01646 | -0.05856 | 0.07645 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P4_minus_P3 | brier | -0.01372 | -0.04822 | 0.00179 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P6_minus_P5 | auroc | -0.05269 | -0.1108 | 0.07095 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P6_minus_P5 | brier | -0.0004899 | -0.01296 | 0.004364 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P5_minus_P3 | auroc | 0.03348 | -0.2542 | 0.2035 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | fixed_prediction | P5_minus_P3 | brier | -0.03052 | -0.05609 | 0.02493 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P2_minus_P1 | auroc | 0.02619 | -0.03034 | 0.0794 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P2_minus_P1 | brier | -0.01095 | -0.02477 | 0.003103 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P4_minus_P3 | auroc | -0.01115 | -0.04524 | 0.01776 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P4_minus_P3 | brier | 0.006028 | -0.005756 | 0.01859 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P6_minus_P5 | auroc | -0.01099 | -0.03536 | 0.01207 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P6_minus_P5 | brier | 0.005999 | -0.0006146 | 0.01326 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P5_minus_P3 | auroc | 0.05464 | -0.001472 | 0.09779 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | fixed_prediction | P5_minus_P3 | brier | -0.01436 | -0.02894 | -0.0005782 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P2_minus_P1 | auroc | 0.1064 | -0.07616 | 0.1783 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P2_minus_P1 | brier | -0.009969 | -0.02278 | 0.04949 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P4_minus_P3 | auroc | -0.01915 | -0.08536 | 0.01274 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P4_minus_P3 | brier | 0.005892 | -0.002513 | 0.0399 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P6_minus_P5 | auroc | -0.02035 | -0.06648 | 0.02109 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P6_minus_P5 | brier | 0.004768 | -0.002115 | 0.03153 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P5_minus_P3 | auroc | 0.009473 | -0.06359 | 0.07016 | 1000 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | complete_refit | P5_minus_P3 | brier | -0.001175 | -0.01634 | 0.02445 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P2_minus_P1 | auroc | 0.06957 | -0.1375 | 0.4308 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P2_minus_P1 | brier | -0.004085 | -0.03822 | 0.02054 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P4_minus_P3 | auroc | 0.02907 | -0.0875 | 0.07144 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P4_minus_P3 | brier | 0.0009112 | -0.005151 | 0.01584 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P6_minus_P5 | auroc | -0.0241 | -0.1043 | 0.04814 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P6_minus_P5 | brier | -2.574e-05 | -0.0114 | 0.01542 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P5_minus_P3 | auroc | 0.0227 | -0.1256 | 0.127 | 1000 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | complete_refit | P5_minus_P3 | brier | -0.006557 | -0.02012 | 0.02201 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P2_minus_P1 | auroc | 0.02619 | -0.0866 | 0.08407 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P2_minus_P1 | brier | -0.01095 | -0.03401 | 0.07827 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P4_minus_P3 | auroc | -0.01115 | -0.07815 | 0.02465 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P4_minus_P3 | brier | 0.006028 | -0.01798 | 0.09012 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P6_minus_P5 | auroc | -0.01099 | -0.05055 | 0.02763 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P6_minus_P5 | brier | 0.005999 | -0.01639 | 0.03601 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P5_minus_P3 | auroc | 0.05464 | -0.01454 | 0.1177 | 1000 | 1000 |
| Holter_LOCO | M17_LogisticHazard | complete_refit | P5_minus_P3 | brier | -0.01436 | -0.0769 | 0.016 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P2_minus_P1 | auroc | 0.09995 | -0.05088 | 0.4866 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P2_minus_P1 | brier | -0.007132 | -0.07767 | 0.03357 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P4_minus_P3 | auroc | 0.01646 | -0.04947 | 0.1006 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P4_minus_P3 | brier | -0.01372 | -0.06089 | 0.004648 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P6_minus_P5 | auroc | -0.05269 | -0.1031 | 0.07384 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P6_minus_P5 | brier | -0.0004899 | -0.01509 | 0.008682 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P5_minus_P3 | auroc | 0.03348 | -0.2536 | 0.2982 | 1000 | 1000 |
| Vilnius_external | M17_LogisticHazard | complete_refit | P5_minus_P3 | brier | -0.03052 | -0.07549 | 0.02729 | 1000 | 1000 |

Low burden-only AUROC on density-defined samples reflects changes across cohort distributions, prevalence, and the weak continuous positive-burden relationship. For example, The density-defined IRIDIA cohort had 44.3% KM termination probability but mean predicted burden-only probability 73.1% (regularized model), with AUROC 0.341. Pooled AUROC was 0.396 versus macro mean 0.436; equal-patient weighting was 0.443. The fixed-prediction interval for adding density to burden in the regularized model differed from the complete model-refitting interval (−0.076 to 0.178). In the complete training-plus-test resampling, the incremental benefit is uncertain. The 1,000 full-refit intervals are recorded per model and population. The risk output is termination probability and was tested independently; no predictions are inverted. The prior all-eligible external SurvivalPFN result was AUROC 0.720→0.806→0.788 for conventional history, prior individual outcomes, then density (116 episodes, 16 patients); corrected Brier 0.174→0.146→0.144. This pretrained model evidence is supplementary.

Five repeated patient-grouped splits compare matched 6/24-hour Vilnius histories; these are internal assessments. The 200 complete refits per model use one grouped split per draw, preserving the same original patient in a single fold when resampled. These comparatively smaller internal refit samples reflect computational cost and the 13-patient support; exact requested and valid draws are reported. [Matched incremental metrics](../results/matched_window_incremental_metrics.csv). See [matched comparison](../results/matched_window_prediction_contrasts.csv), [cohort-specific scores](../results/prediction_comparisons.csv), [calibration bins](../results/calibration_summary.csv), [calibration plots](../figures/FIG_S3_CALIBRATION.pdf), [pooled and equal-patient AUC](../results/prediction_pooled_and_patient_weighted.csv) and [incremental performance figure](../figures/FIG8_INCREMENTAL_PREDICTION.pdf).
