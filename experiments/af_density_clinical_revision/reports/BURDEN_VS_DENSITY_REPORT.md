# Burden and density

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

At a given total AF time, density measures concentration of the preceding AF. A patient with no prior AF has burden zero and undefined density. The 166 zero-burden episodes (128 patients) had an estimated 20.1% probability of termination within 60 minutes after the landmark. With positive burden, the unadjusted probabilities are substantially higher. This is an observed pattern in different patients and cohorts. Conditioning on density being defined removes the zero-burden group, and a linear burden effect is then near zero.

| feature | group | episodes | patients | events | controls | censored | prob | lo | hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burden_group | 0 | 166 | 128 | 33 | 130 | 3 | 0.201 | 0.139 | 0.265 |
| burden_group | 0–25 | 115 | 66 | 71 | 42 | 2 | 0.623 | 0.531 | 0.714 |
| burden_group | 25–50 | 59 | 32 | 38 | 20 | 1 | 0.644 | 0.458 | 0.763 |
| burden_group | 50–75 | 55 | 20 | 42 | 12 | 1 | 0.772 | 0.600 | 0.875 |
| burden_group | 75–100 | 223 | 31 | 163 | 55 | 5 | 0.740 | 0.598 | 0.816 |
| density_group | 0–0.25 | 18 | 7 | 11 | 7 | 0 | 0.611 | 0.455 | 0.739 |
| density_group | 0.25–0.50 | 117 | 19 | 97 | 18 | 2 | 0.840 | 0.729 | 0.911 |
| density_group | 0.50–0.75 | 74 | 24 | 56 | 16 | 2 | 0.761 | 0.645 | 0.851 |
| density_group | 0.75–1 | 243 | 98 | 150 | 88 | 5 | 0.624 | 0.540 | 0.693 |

## Burden by cohort

The estimates below are unadjusted Kaplan–Meier estimates by minute 66 from onset, with patient-bootstrap intervals. Small groups have limited support.

| cohort | group | episodes | patients | prob | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| IRIDIA | 0 | 146 | 109 | 0.166 | 0.111 | 0.230 |
| IRIDIA | 0–25 | 42 | 25 | 0.561 | 0.417 | 0.670 |
| IRIDIA | 25–50 | 21 | 15 | 0.333 | 0.062 | 0.571 |
| IRIDIA | 50–75 | 10 | 8 | 0.300 | 0.083 | 0.579 |
| IRIDIA | 75–100 | 7 | 3 | 0.286 | 0.000 | 0.500 |
| LTAFDB | 0 | 1 | 1 | 0.000 | 0.000 | 0.000 |
| LTAFDB | 0–25 | 35 | 18 | 0.657 | 0.453 | 0.817 |
| LTAFDB | 25–50 | 19 | 9 | 0.789 | 0.444 | 0.958 |
| LTAFDB | 50–75 | 21 | 8 | 0.833 | 0.571 | 1.000 |
| LTAFDB | 75–100 | 179 | 18 | 0.783 | 0.624 | 0.854 |
| SHDB | 0 | 19 | 18 | 0.474 | 0.222 | 0.700 |
| SHDB | 0–25 | 38 | 23 | 0.658 | 0.433 | 0.813 |
| SHDB | 25–50 | 19 | 8 | 0.842 | 0.583 | 0.958 |
| SHDB | 50–75 | 24 | 4 | 0.917 | 0.625 | 0.984 |
| SHDB | 75–100 | 37 | 10 | 0.622 | 0.372 | 0.789 |

The burden-only model in all eligible episodes has HR 1.033 (1.001–1.067). The density-defined M1 HR is 1.002 (0.968–1.037). In a sensitivity model with an explicit zero-burden indicator, the positive-burden slope was nearly flat (HR 1.002, 0.967–1.038), while zero burden had HR 0.448 (0.332–0.605) relative to positive burden at the model intercept. This pattern is contingent on the model and historical eligibility. The adjusted density association is HR 0.946 (0.899–0.996) and becomes 1.039 (0.964–1.119) with conventional episode history.

Figure 2 standardizes predicted termination probabilities to the observed episode distribution within the Holter sample. At each plotted density the other modeled features and cohort distribution are retained. This descriptive model-based adjustment may extrapolate across combinations with limited empirical support. Supplement 1 shows actual burden–density scatter, distributions and Kaplan–Meier probabilities; Supplement 2 compares density below/above 0.75 within four predefined burden ranges; Supplement 3 shows burden-group time-to-termination curves. Every group reports episode and patient counts.

| model | density | probability | lo | hi | valid |
| --- | --- | --- | --- | --- | --- |
| M3 | 0.200 | 0.793 | 0.684 | 0.861 | 300 |
| M3 | 0.300 | 0.776 | 0.683 | 0.837 | 300 |
| M3 | 0.400 | 0.759 | 0.679 | 0.811 | 300 |
| M3 | 0.500 | 0.740 | 0.667 | 0.787 | 300 |
| M3 | 0.600 | 0.722 | 0.650 | 0.769 | 300 |
| M3 | 0.700 | 0.703 | 0.632 | 0.752 | 300 |
| M3 | 0.800 | 0.684 | 0.608 | 0.742 | 300 |
| M3 | 0.900 | 0.664 | 0.575 | 0.739 | 300 |
| M3 | 1.000 | 0.645 | 0.544 | 0.737 | 300 |
| M5 | 0.200 | 0.640 | 0.493 | 0.756 | 300 |
| M5 | 0.300 | 0.652 | 0.519 | 0.748 | 300 |
| M5 | 0.400 | 0.664 | 0.549 | 0.743 | 300 |
| M5 | 0.500 | 0.676 | 0.575 | 0.736 | 300 |
| M5 | 0.600 | 0.688 | 0.597 | 0.738 | 300 |
| M5 | 0.700 | 0.700 | 0.609 | 0.751 | 300 |
| M5 | 0.800 | 0.712 | 0.624 | 0.768 | 300 |
| M5 | 0.900 | 0.723 | 0.624 | 0.792 | 300 |
| M5 | 1.000 | 0.734 | 0.617 | 0.814 | 300 |
