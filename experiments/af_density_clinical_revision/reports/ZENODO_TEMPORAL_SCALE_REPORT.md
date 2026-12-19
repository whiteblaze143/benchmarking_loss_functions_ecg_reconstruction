# Longer history in Zenodo

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

The fixed six-minute landmark and 60-minute residual horizon are used throughout. Strict coverage and ≥95% known rhythm are shown; the relaxed estimate uses observed AF as a fraction of known time for burden and full-window density with unknown intervals assigned non-AF. Natural eligibility and exact matched density-defined episodes are distinct populations.

| coverage | W_hours | population | episodes | patients | defined | defined_patients | undefined | coverage_median | coverage_min | density_median | ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict100 | 1 | natural | 158 | 20 | 123 | 13 | 35 | 1.000 | 1.000 | 0.951 | 32 |
| strict100 | 1 | matched_density_defined | 97 | 11 | 97 | 11 | 0 | 1.000 | 1.000 | 0.921 | 24 |
| strict100 | 3 | natural | 132 | 17 | 111 | 11 | 21 | 1.000 | 1.000 | 0.924 | 19 |
| strict100 | 3 | matched_density_defined | 100 | 11 | 100 | 11 | 0 | 1.000 | 1.000 | 0.919 | 17 |
| strict100 | 6 | natural | 116 | 16 | 101 | 11 | 15 | 1.000 | 1.000 | 0.942 | 14 |
| strict100 | 6 | matched_density_defined | 101 | 11 | 101 | 11 | 0 | 1.000 | 1.000 | 0.942 | 14 |
| strict100 | 12 | natural | 72 | 14 | 64 | 10 | 8 | 1.000 | 1.000 | 0.942 | 9 |
| strict100 | 12 | matched_density_defined | 64 | 10 | 64 | 10 | 0 | 1.000 | 1.000 | 0.942 | 9 |
| strict100 | 24 | natural | 38 | 8 | 34 | 6 | 4 | 1.000 | 1.000 | 0.777 | 3 |
| strict100 | 24 | matched_density_defined | 32 | 6 | 32 | 6 | 0 | 1.000 | 1.000 | 0.747 | 2 |
| strict100 | 48 | natural | 5 | 3 | 3 | 2 | 2 | 1.000 | 1.000 | 0.761 | 1 |
| strict100 | 48 | matched_density_defined | 2 | 1 | 2 | 1 | 0 | 1.000 | 1.000 | 0.627 | 0 |
| strict100 | 72 | natural | 1 | 1 | 1 | 1 | 0 | 1.000 | 1.000 | 1.000 | 1 |
| strict100 | 72 | matched_density_defined | 0 | 0 | 0 | 0 | 0 | — | — | — | 0 |
| coverage95 | 1 | natural | 181 | 22 | 140 | 14 | 41 | 1.000 | 0.962 | 0.941 | 33 |
| coverage95 | 1 | matched_density_defined | 134 | 12 | 134 | 12 | 0 | 1.000 | 0.962 | 0.936 | 32 |
| coverage95 | 3 | natural | 177 | 20 | 147 | 13 | 30 | 1.000 | 0.954 | 0.917 | 23 |
| coverage95 | 3 | matched_density_defined | 145 | 13 | 145 | 13 | 0 | 1.000 | 0.955 | 0.915 | 23 |
| coverage95 | 6 | natural | 175 | 20 | 149 | 14 | 26 | 1.000 | 0.963 | 0.940 | 19 |
| coverage95 | 6 | matched_density_defined | 149 | 14 | 149 | 14 | 0 | 1.000 | 0.963 | 0.940 | 19 |
| coverage95 | 12 | natural | 170 | 20 | 150 | 15 | 20 | 1.000 | 0.953 | 0.906 | 13 |
| coverage95 | 12 | matched_density_defined | 146 | 14 | 146 | 14 | 0 | 1.000 | 0.961 | 0.892 | 12 |
| coverage95 | 24 | natural | 161 | 19 | 149 | 14 | 12 | 0.999 | 0.974 | 0.836 | 9 |
| coverage95 | 24 | matched_density_defined | 138 | 13 | 138 | 13 | 0 | 0.999 | 0.974 | 0.796 | 6 |
| coverage95 | 48 | natural | 143 | 19 | 136 | 16 | 7 | 0.999 | 0.956 | 0.563 | 5 |
| coverage95 | 48 | matched_density_defined | 121 | 13 | 121 | 13 | 0 | 0.999 | 0.976 | 0.530 | 3 |
| coverage95 | 72 | natural | 111 | 18 | 109 | 17 | 2 | 0.999 | 0.958 | 0.563 | 4 |
| coverage95 | 72 | matched_density_defined | 95 | 13 | 95 | 13 | 0 | 0.999 | 0.958 | 0.518 | 2 |

Cox models with full observed remaining follow-up on the natural and matched samples:

| coverage | W_hours | population | model | episodes | patients | hr | lo | hi | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict100 | 1 | natural | M3 | 123 | 13 | 0.889 | 0.835 | 0.947 | fit |
| strict100 | 1 | natural | M5 | 123 | 13 | 0.896 | 0.769 | 1.045 | fit |
| strict100 | 1 | matched_alt | M3 | 97 | 11 | 0.903 | 0.848 | 0.961 | fit |
| strict100 | 1 | matched_alt | M5 | 97 | 11 | 0.891 | 0.774 | 1.027 | fit |
| strict100 | 1 | matched_6h | M3 | 97 | 11 | 0.886 | 0.739 | 1.064 | fit |
| strict100 | 1 | matched_6h | M5 | 97 | 11 | 0.932 | 0.791 | 1.098 | fit |
| strict100 | 3 | natural | M3 | 111 | 11 | 0.890 | 0.783 | 1.012 | fit |
| strict100 | 3 | natural | M5 | 111 | 11 | 0.920 | 0.826 | 1.024 | fit |
| strict100 | 3 | matched_alt | M3 | 100 | 11 | 0.904 | 0.805 | 1.015 | fit |
| strict100 | 3 | matched_alt | M5 | 100 | 11 | 0.932 | 0.843 | 1.031 | fit |
| strict100 | 3 | matched_6h | M3 | 100 | 11 | 0.881 | 0.734 | 1.058 | fit |
| strict100 | 3 | matched_6h | M5 | 100 | 11 | 0.964 | 0.812 | 1.145 | fit |
| strict100 | 6 | natural | M3 | 101 | 11 | 0.882 | 0.734 | 1.061 | fit |
| strict100 | 6 | natural | M5 | 101 | 11 | 0.964 | 0.812 | 1.143 | fit |
| strict100 | 6 | matched_alt | M3 | 101 | 11 | 0.882 | 0.734 | 1.061 | fit |
| strict100 | 6 | matched_alt | M5 | 101 | 11 | 0.964 | 0.812 | 1.143 | fit |
| strict100 | 6 | matched_6h | M3 | 101 | 11 | 0.882 | 0.734 | 1.061 | fit |
| strict100 | 6 | matched_6h | M5 | 101 | 11 | 0.964 | 0.812 | 1.143 | fit |
| strict100 | 12 | natural | M3 | 64 | 10 | 0.968 | 0.879 | 1.066 | fit |
| strict100 | 12 | natural | M5 | 64 | 10 | 1.029 | 0.923 | 1.146 | fit |
| strict100 | 12 | matched_alt | M3 | 64 | 10 | 0.968 | 0.879 | 1.066 | fit |
| strict100 | 12 | matched_alt | M5 | 64 | 10 | 1.029 | 0.923 | 1.146 | fit |
| strict100 | 12 | matched_6h | M3 | 64 | 10 | 0.996 | 0.835 | 1.187 | fit |
| strict100 | 12 | matched_6h | M5 | 64 | 10 | 1.095 | 0.955 | 1.257 | fit |
| strict100 | 24 | natural | M3 | 34 | 6 | — | — | — | unsupported |
| strict100 | 24 | natural | M5 | 34 | 6 | — | — | — | unsupported |
| strict100 | 24 | matched_alt | M3 | 32 | 6 | — | — | — | unsupported |
| strict100 | 24 | matched_alt | M5 | 32 | 6 | — | — | — | unsupported |
| strict100 | 24 | matched_6h | M3 | 32 | 6 | — | — | — | unsupported |
| strict100 | 24 | matched_6h | M5 | 32 | 6 | — | — | — | unsupported |
| strict100 | 48 | natural | M3 | 3 | 2 | — | — | — | unsupported |
| strict100 | 48 | natural | M5 | 3 | 2 | — | — | — | unsupported |
| strict100 | 48 | matched_alt | M3 | 2 | 1 | — | — | — | unsupported |
| strict100 | 48 | matched_alt | M5 | 2 | 1 | — | — | — | unsupported |
| strict100 | 48 | matched_6h | M3 | 2 | 1 | — | — | — | unsupported |
| strict100 | 48 | matched_6h | M5 | 2 | 1 | — | — | — | unsupported |
| strict100 | 72 | natural | M3 | 1 | 1 | — | — | — | unsupported |
| strict100 | 72 | natural | M5 | 1 | 1 | — | — | — | unsupported |
| strict100 | 72 | matched_alt | M3 | 0 | 0 | — | — | — | unsupported |
| strict100 | 72 | matched_alt | M5 | 0 | 0 | — | — | — | unsupported |
| strict100 | 72 | matched_6h | M3 | 0 | 0 | — | — | — | unsupported |
| strict100 | 72 | matched_6h | M5 | 0 | 0 | — | — | — | unsupported |
| coverage95 | 1 | natural | M3 | 140 | 14 | 0.890 | 0.849 | 0.933 | fit |
| coverage95 | 1 | natural | M5 | 140 | 14 | 0.879 | 0.773 | 1.000 | fit |
| coverage95 | 1 | matched_alt | M3 | 134 | 12 | 0.901 | 0.860 | 0.945 | fit |
| coverage95 | 1 | matched_alt | M5 | 134 | 12 | 0.873 | 0.757 | 1.006 | fit |
| coverage95 | 1 | matched_6h | M3 | 134 | 12 | 0.902 | 0.751 | 1.084 | fit |
| coverage95 | 1 | matched_6h | M5 | 134 | 12 | 0.953 | 0.819 | 1.109 | fit |
| coverage95 | 3 | natural | M3 | 147 | 13 | 0.909 | 0.790 | 1.047 | fit |
| coverage95 | 3 | natural | M5 | 147 | 13 | 0.955 | 0.845 | 1.081 | fit |
| coverage95 | 3 | matched_alt | M3 | 145 | 13 | 0.911 | 0.791 | 1.049 | fit |
| coverage95 | 3 | matched_alt | M5 | 145 | 13 | 0.955 | 0.845 | 1.079 | fit |
| coverage95 | 3 | matched_6h | M3 | 145 | 13 | 0.887 | 0.740 | 1.065 | fit |
| coverage95 | 3 | matched_6h | M5 | 145 | 13 | 0.935 | 0.807 | 1.084 | fit |
| coverage95 | 6 | natural | M3 | 149 | 14 | 0.884 | 0.733 | 1.067 | fit |
| coverage95 | 6 | natural | M5 | 149 | 14 | 0.939 | 0.808 | 1.092 | fit |
| coverage95 | 6 | matched_alt | M3 | 149 | 14 | 0.884 | 0.733 | 1.067 | fit |
| coverage95 | 6 | matched_alt | M5 | 149 | 14 | 0.939 | 0.808 | 1.092 | fit |
| coverage95 | 6 | matched_6h | M3 | 149 | 14 | 0.884 | 0.733 | 1.067 | fit |
| coverage95 | 6 | matched_6h | M5 | 149 | 14 | 0.939 | 0.808 | 1.092 | fit |
| coverage95 | 12 | natural | M3 | 150 | 15 | 0.890 | 0.781 | 1.013 | fit |
| coverage95 | 12 | natural | M5 | 150 | 15 | 0.938 | 0.858 | 1.027 | fit |
| coverage95 | 12 | matched_alt | M3 | 146 | 14 | 0.890 | 0.779 | 1.017 | fit |
| coverage95 | 12 | matched_alt | M5 | 146 | 14 | 0.937 | 0.857 | 1.026 | fit |
| coverage95 | 12 | matched_6h | M3 | 146 | 14 | 0.886 | 0.737 | 1.065 | fit |
| coverage95 | 12 | matched_6h | M5 | 146 | 14 | 0.937 | 0.807 | 1.088 | fit |
| coverage95 | 24 | natural | M3 | 149 | 14 | 0.856 | 0.755 | 0.970 | fit |
| coverage95 | 24 | natural | M5 | 149 | 14 | 0.885 | 0.790 | 0.991 | fit |
| coverage95 | 24 | matched_alt | M3 | 138 | 13 | 0.883 | 0.781 | 0.999 | fit |
| coverage95 | 24 | matched_alt | M5 | 138 | 13 | 0.903 | 0.809 | 1.007 | fit |
| coverage95 | 24 | matched_6h | M3 | 138 | 13 | 0.906 | 0.751 | 1.093 | fit |
| coverage95 | 24 | matched_6h | M5 | 138 | 13 | 0.931 | 0.784 | 1.105 | fit |
| coverage95 | 48 | natural | M3 | 136 | 16 | 0.854 | 0.770 | 0.947 | fit |
| coverage95 | 48 | natural | M5 | 136 | 16 | 0.924 | 0.862 | 0.990 | fit |
| coverage95 | 48 | matched_alt | M3 | 121 | 13 | 0.883 | 0.799 | 0.977 | fit |
| coverage95 | 48 | matched_alt | M5 | 121 | 13 | 0.919 | 0.857 | 0.985 | fit |
| coverage95 | 48 | matched_6h | M3 | 121 | 13 | 0.924 | 0.758 | 1.127 | fit |
| coverage95 | 48 | matched_6h | M5 | 121 | 13 | 0.933 | 0.784 | 1.111 | fit |
| coverage95 | 72 | natural | M3 | 109 | 17 | 0.887 | 0.804 | 0.979 | fit |
| coverage95 | 72 | natural | M5 | 109 | 17 | 0.988 | 0.850 | 1.148 | fit |
| coverage95 | 72 | matched_alt | M3 | 95 | 13 | 0.934 | 0.850 | 1.027 | fit |
| coverage95 | 72 | matched_alt | M5 | 95 | 13 | 1.012 | 0.872 | 1.173 | fit |
| coverage95 | 72 | matched_6h | M3 | 95 | 13 | 0.979 | 0.849 | 1.128 | fit |
| coverage95 | 72 | matched_6h | M5 | 95 | 13 | 0.983 | 0.857 | 1.126 | fit |

Direct alternatives versus six-hour density coefficient differences, adjusting for both window burdens and both density measures, with 300 patient-refitting draws:

| coverage | W_hours | episodes | patients | hr_alt | hr_6h | coefficient_diff | lo | hi | valid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict100 | 1 | 97 | 11 | 0.910 | 0.881 | 0.032 | -0.145 | 0.303 | 300 | fit |
| strict100 | 3 | 100 | 11 | 0.957 | 0.854 | 0.114 | -0.019 | 0.480 | 300 | fit |
| strict100 | 6 | 101 | 11 | — | — | — | — | — | — | reference |
| strict100 | 12 | 64 | 10 | 0.949 | 1.025 | -0.077 | -5.485 | 1.768 | 300 | fit |
| strict100 | 24 | 32 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | 2 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | 0 | 0 | — | — | — | — | — | — | unsupported |
| coverage95 | 1 | 134 | 12 | 0.912 | 0.904 | 0.009 | -0.292 | 0.186 | 300 | fit |
| coverage95 | 3 | 145 | 13 | 0.951 | 0.876 | 0.082 | -0.323 | 0.292 | 300 | fit |
| coverage95 | 6 | 149 | 14 | — | — | — | — | — | — | reference |
| coverage95 | 12 | 146 | 14 | 0.880 | 0.932 | -0.058 | -0.244 | 0.189 | 300 | fit |
| coverage95 | 24 | 138 | 13 | 0.839 | 0.938 | -0.111 | -0.349 | -0.004 | 300 | fit |
| coverage95 | 48 | 121 | 13 | 0.832 | 0.966 | -0.149 | -0.311 | 0.031 | 300 | fit |
| coverage95 | 72 | 95 | 13 | 0.842 | 0.998 | -0.170 | -0.335 | 0.047 | 300 | fit |

Patient-grouped internal prediction contrasts (increment from adding density to conventional history plus prior termination outcomes):

| coverage | W_hours | population | model | episodes | patients | delta_auc | auc_lo | auc_hi | delta_brier | brier_lo | brier_hi | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict100 | 1 | natural | M03_RegDiscreteLogit | 123 | 13 | -0.002 | -0.038 | 0.037 | 0.004 | -0.005 | 0.011 | fit |
| strict100 | 1 | natural | M17_LogisticHazard | 123 | 13 | -0.041 | -0.209 | 0.027 | 0.013 | 0.003 | 0.032 | fit |
| strict100 | 1 | matched_alt | M03_RegDiscreteLogit | 97 | 11 | 0.022 | 0.006 | 0.056 | -0.000 | -0.003 | 0.001 | fit |
| strict100 | 1 | matched_alt | M17_LogisticHazard | 97 | 11 | -0.002 | -0.091 | 0.059 | 0.005 | 0.000 | 0.014 | fit |
| strict100 | 1 | matched_6h | M03_RegDiscreteLogit | 97 | 11 | -0.002 | -0.063 | 0.047 | 0.002 | -0.011 | 0.015 | fit |
| strict100 | 1 | matched_6h | M17_LogisticHazard | 97 | 11 | -0.008 | -0.162 | 0.089 | 0.001 | -0.015 | 0.017 | fit |
| strict100 | 3 | natural | M03_RegDiscreteLogit | 111 | 11 | 0.036 | -0.008 | 0.106 | -0.002 | -0.008 | 0.001 | fit |
| strict100 | 3 | natural | M17_LogisticHazard | 111 | 11 | -0.010 | -0.070 | 0.059 | 0.009 | 0.001 | 0.030 | fit |
| strict100 | 3 | matched_alt | M03_RegDiscreteLogit | 100 | 11 | 0.026 | -0.006 | 0.075 | -0.003 | -0.010 | -0.000 | fit |
| strict100 | 3 | matched_alt | M17_LogisticHazard | 100 | 11 | 0.015 | -0.077 | 0.071 | 0.005 | -0.003 | 0.023 | fit |
| strict100 | 3 | matched_6h | M03_RegDiscreteLogit | 100 | 11 | 0.007 | -0.037 | 0.094 | 0.008 | -0.007 | 0.020 | fit |
| strict100 | 3 | matched_6h | M17_LogisticHazard | 100 | 11 | -0.016 | -0.151 | 0.079 | 0.002 | -0.015 | 0.018 | fit |
| strict100 | 6 | natural | M03_RegDiscreteLogit | 101 | 11 | -0.011 | -0.071 | 0.076 | 0.009 | -0.006 | 0.020 | fit |
| strict100 | 6 | natural | M17_LogisticHazard | 101 | 11 | -0.020 | -0.164 | 0.081 | 0.003 | -0.015 | 0.020 | fit |
| strict100 | 6 | matched_alt | M03_RegDiscreteLogit | 101 | 11 | -0.011 | -0.071 | 0.076 | 0.009 | -0.006 | 0.020 | fit |
| strict100 | 6 | matched_alt | M17_LogisticHazard | 101 | 11 | -0.020 | -0.164 | 0.081 | 0.003 | -0.015 | 0.020 | fit |
| strict100 | 6 | matched_6h | M03_RegDiscreteLogit | 101 | 11 | -0.011 | -0.071 | 0.076 | 0.009 | -0.006 | 0.020 | fit |
| strict100 | 6 | matched_6h | M17_LogisticHazard | 101 | 11 | -0.020 | -0.164 | 0.081 | 0.003 | -0.015 | 0.020 | fit |
| strict100 | 12 | natural | M03_RegDiscreteLogit | 64 | 10 | -0.155 | -0.347 | 0.000 | -0.109 | -0.175 | 0.011 | fit |
| strict100 | 12 | natural | M17_LogisticHazard | 64 | 10 | -0.050 | -0.190 | 0.166 | -0.025 | -0.040 | 0.014 | fit |
| strict100 | 12 | matched_alt | M03_RegDiscreteLogit | 64 | 10 | -0.155 | -0.347 | 0.000 | -0.109 | -0.175 | 0.011 | fit |
| strict100 | 12 | matched_alt | M17_LogisticHazard | 64 | 10 | -0.050 | -0.190 | 0.166 | -0.025 | -0.040 | 0.014 | fit |
| strict100 | 12 | matched_6h | M03_RegDiscreteLogit | 64 | 10 | -0.002 | -0.054 | 0.063 | 0.151 | -0.009 | 0.237 | fit |
| strict100 | 12 | matched_6h | M17_LogisticHazard | 64 | 10 | -0.075 | -0.148 | 0.095 | 0.046 | -0.026 | 0.071 | fit |
| strict100 | 24 | natural | M03_RegDiscreteLogit | 34 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 24 | natural | M17_LogisticHazard | 34 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 24 | matched_alt | M03_RegDiscreteLogit | 32 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 24 | matched_alt | M17_LogisticHazard | 32 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 24 | matched_6h | M03_RegDiscreteLogit | 32 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 24 | matched_6h | M17_LogisticHazard | 32 | 6 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | natural | M03_RegDiscreteLogit | 3 | 2 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | natural | M17_LogisticHazard | 3 | 2 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | matched_alt | M03_RegDiscreteLogit | 2 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | matched_alt | M17_LogisticHazard | 2 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | matched_6h | M03_RegDiscreteLogit | 2 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 48 | matched_6h | M17_LogisticHazard | 2 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | natural | M03_RegDiscreteLogit | 1 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | natural | M17_LogisticHazard | 1 | 1 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | matched_alt | M03_RegDiscreteLogit | 0 | 0 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | matched_alt | M17_LogisticHazard | 0 | 0 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | matched_6h | M03_RegDiscreteLogit | 0 | 0 | — | — | — | — | — | — | unsupported |
| strict100 | 72 | matched_6h | M17_LogisticHazard | 0 | 0 | — | — | — | — | — | — | unsupported |
| coverage95 | 1 | natural | M03_RegDiscreteLogit | 140 | 14 | 0.005 | -0.028 | 0.052 | 0.004 | -0.009 | 0.015 | fit |
| coverage95 | 1 | natural | M17_LogisticHazard | 140 | 14 | -0.017 | -0.121 | 0.056 | 0.013 | -0.000 | 0.029 | fit |
| coverage95 | 1 | matched_alt | M03_RegDiscreteLogit | 134 | 12 | 0.018 | -0.005 | 0.061 | 0.003 | -0.013 | 0.017 | fit |
| coverage95 | 1 | matched_alt | M17_LogisticHazard | 134 | 12 | -0.000 | -0.072 | 0.067 | 0.011 | -0.002 | 0.029 | fit |
| coverage95 | 1 | matched_6h | M03_RegDiscreteLogit | 134 | 12 | -0.023 | -0.067 | -0.003 | 0.011 | -0.001 | 0.031 | fit |
| coverage95 | 1 | matched_6h | M17_LogisticHazard | 134 | 12 | -0.055 | -0.177 | 0.005 | 0.009 | -0.003 | 0.029 | fit |
| coverage95 | 3 | natural | M03_RegDiscreteLogit | 147 | 13 | 0.004 | -0.038 | 0.037 | -0.001 | -0.003 | 0.003 | fit |
| coverage95 | 3 | natural | M17_LogisticHazard | 147 | 13 | -0.046 | -0.147 | -0.007 | 0.012 | 0.001 | 0.027 | fit |
| coverage95 | 3 | matched_alt | M03_RegDiscreteLogit | 145 | 13 | -0.018 | -0.058 | 0.014 | 0.001 | -0.002 | 0.009 | fit |
| coverage95 | 3 | matched_alt | M17_LogisticHazard | 145 | 13 | -0.082 | -0.215 | -0.027 | 0.019 | 0.004 | 0.043 | fit |
| coverage95 | 3 | matched_6h | M03_RegDiscreteLogit | 145 | 13 | -0.028 | -0.089 | 0.001 | 0.011 | -0.001 | 0.029 | fit |
| coverage95 | 3 | matched_6h | M17_LogisticHazard | 145 | 13 | -0.032 | -0.103 | 0.040 | 0.008 | -0.015 | 0.035 | fit |
| coverage95 | 6 | natural | M03_RegDiscreteLogit | 149 | 14 | -0.037 | -0.111 | -0.005 | 0.016 | 0.001 | 0.043 | fit |
| coverage95 | 6 | natural | M17_LogisticHazard | 149 | 14 | -0.034 | -0.099 | 0.029 | 0.009 | -0.011 | 0.035 | fit |
| coverage95 | 6 | matched_alt | M03_RegDiscreteLogit | 149 | 14 | -0.037 | -0.111 | -0.005 | 0.016 | 0.001 | 0.043 | fit |
| coverage95 | 6 | matched_alt | M17_LogisticHazard | 149 | 14 | -0.034 | -0.099 | 0.029 | 0.009 | -0.011 | 0.035 | fit |
| coverage95 | 6 | matched_6h | M03_RegDiscreteLogit | 149 | 14 | -0.037 | -0.111 | -0.005 | 0.016 | 0.001 | 0.043 | fit |
| coverage95 | 6 | matched_6h | M17_LogisticHazard | 149 | 14 | -0.034 | -0.099 | 0.029 | 0.009 | -0.011 | 0.035 | fit |
| coverage95 | 12 | natural | M03_RegDiscreteLogit | 150 | 15 | -0.015 | -0.054 | 0.001 | 0.002 | -0.002 | 0.006 | fit |
| coverage95 | 12 | natural | M17_LogisticHazard | 150 | 15 | 0.011 | -0.023 | 0.090 | -0.001 | -0.013 | 0.011 | fit |
| coverage95 | 12 | matched_alt | M03_RegDiscreteLogit | 146 | 14 | -0.008 | -0.043 | 0.016 | 0.002 | -0.003 | 0.005 | fit |
| coverage95 | 12 | matched_alt | M17_LogisticHazard | 146 | 14 | 0.010 | -0.035 | 0.102 | -0.005 | -0.021 | 0.009 | fit |
| coverage95 | 12 | matched_6h | M03_RegDiscreteLogit | 146 | 14 | -0.031 | -0.084 | -0.011 | 0.012 | 0.001 | 0.033 | fit |
| coverage95 | 12 | matched_6h | M17_LogisticHazard | 146 | 14 | -0.035 | -0.099 | 0.014 | 0.009 | -0.008 | 0.034 | fit |
| coverage95 | 24 | natural | M03_RegDiscreteLogit | 149 | 14 | -0.000 | -0.063 | 0.112 | 0.006 | -0.018 | 0.019 | fit |
| coverage95 | 24 | natural | M17_LogisticHazard | 149 | 14 | 0.038 | -0.017 | 0.159 | -0.006 | -0.030 | 0.011 | fit |
| coverage95 | 24 | matched_alt | M03_RegDiscreteLogit | 138 | 13 | 0.019 | -0.070 | 0.253 | 0.003 | -0.025 | 0.018 | fit |
| coverage95 | 24 | matched_alt | M17_LogisticHazard | 138 | 13 | 0.058 | 0.000 | 0.329 | -0.018 | -0.062 | 0.002 | fit |
| coverage95 | 24 | matched_6h | M03_RegDiscreteLogit | 138 | 13 | -0.009 | -0.060 | 0.021 | 0.010 | -0.000 | 0.031 | fit |
| coverage95 | 24 | matched_6h | M17_LogisticHazard | 138 | 13 | -0.019 | -0.097 | 0.058 | 0.007 | -0.020 | 0.032 | fit |
| coverage95 | 48 | natural | M03_RegDiscreteLogit | 136 | 16 | 0.002 | -0.100 | 0.110 | 0.004 | -0.022 | 0.035 | fit |
| coverage95 | 48 | natural | M17_LogisticHazard | 136 | 16 | 0.038 | -0.011 | 0.143 | -0.002 | -0.024 | 0.013 | fit |
| coverage95 | 48 | matched_alt | M03_RegDiscreteLogit | 121 | 13 | 0.054 | -0.047 | 0.324 | -0.001 | -0.034 | 0.030 | fit |
| coverage95 | 48 | matched_alt | M17_LogisticHazard | 121 | 13 | 0.040 | -0.002 | 0.156 | 0.000 | -0.027 | 0.017 | fit |
| coverage95 | 48 | matched_6h | M03_RegDiscreteLogit | 121 | 13 | -0.014 | -0.072 | 0.002 | 0.019 | 0.001 | 0.060 | fit |
| coverage95 | 48 | matched_6h | M17_LogisticHazard | 121 | 13 | -0.028 | -0.079 | 0.011 | 0.018 | -0.018 | 0.072 | fit |
| coverage95 | 72 | natural | M03_RegDiscreteLogit | 109 | 17 | -0.018 | -0.120 | 0.023 | 0.018 | -0.003 | 0.058 | fit |
| coverage95 | 72 | natural | M17_LogisticHazard | 109 | 17 | 0.031 | -0.086 | 0.102 | -0.009 | -0.030 | 0.022 | fit |
| coverage95 | 72 | matched_alt | M03_RegDiscreteLogit | 95 | 13 | -0.007 | -0.141 | 0.052 | 0.021 | -0.001 | 0.081 | fit |
| coverage95 | 72 | matched_alt | M17_LogisticHazard | 95 | 13 | 0.066 | -0.014 | 0.171 | -0.015 | -0.034 | 0.005 | fit |
| coverage95 | 72 | matched_6h | M03_RegDiscreteLogit | 95 | 13 | -0.008 | -0.047 | 0.007 | 0.010 | 0.002 | 0.031 | fit |
| coverage95 | 72 | matched_6h | M17_LogisticHazard | 95 | 13 | -0.015 | -0.097 | 0.062 | 0.003 | -0.022 | 0.027 | fit |

Longer history changes eligibility and density resolution. Under ≥95% known rhythm, the 24-hour versus 6-hour density log-HR difference was −0.111 (95% bootstrap interval −0.349 to −0.004) on 138 episodes from 13 patients, while the 48- and 72-hour intervals included zero. The 12-hour strict comparison was highly unstable. The 24-hour internal M17 density AUROC increment was +0.058 (0.0004–0.329), and the strict 1-hour M03 increment was +0.022 (0.006–0.056); neither is supported consistently across models and windows. These are unadjusted exploratory intervals, and the performance intervals condition on fitted predictions. The 48-hour matched sample contains 121 episodes from 13 patients; the prior model-refitting comparison in the temporal-scale experiment also had intervals spanning zero. Longer histories reduce density ceiling saturation (14/101 at 6h strict vs 5/136 at 48h with ≥95% coverage), while the patient populations differ. No longer window is established as superior.
