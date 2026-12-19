# Within-patient and between-patient associations

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

The within-person term compares an episode with that patient’s mean density over eligible episodes. The between-person term compares patient means. Means here are retrospective descriptive variables; they are not prediction inputs. The patient-stratified model uses patients with repeated episodes, a density change and an event.

| subset | model | n_episodes | n_patients | n_informative_strata | hr_density_within | lo_density_within | hi_density_within | hr_density_mean | lo_density_mean | hi_density_mean | hr_density | lo_density | hi_density | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | mundlak_burden_adjusted | 553 | 117 | 59 | 1.076 | 1.008 | 1.149 | 0.818 | 0.738 | 0.906 | — | — | — | fit |
| all | patient_stratified | 553 | 117 | 59 | — | — | — | — | — | — | 1.095 | 1.014 | 1.183 | fit |
| without_ZENODO | mundlak_burden_adjusted | 452 | 106 | 52 | 1.080 | 1.001 | 1.165 | 0.837 | 0.754 | 0.929 | — | — | — | fit |
| without_ZENODO | patient_stratified | 452 | 106 | 52 | — | — | — | — | — | — | 1.101 | 1.004 | 1.208 | fit |
| without_LTAFDB | mundlak_burden_adjusted | 299 | 81 | 35 | 1.025 | 0.946 | 1.110 | 0.812 | 0.696 | 0.947 | — | — | — | fit |
| without_LTAFDB | patient_stratified | 299 | 81 | 35 | — | — | — | — | — | — | 1.034 | 0.934 | 1.144 | fit |
| ZENODO_only | mundlak_burden_adjusted | 101 | 11 | 7 | 1.088 | 0.998 | 1.186 | 0.636 | 0.511 | 0.791 | — | — | — | fit |
| ZENODO_only | patient_stratified | 101 | 11 | 7 | — | — | — | — | — | — | 1.121 | 1.042 | 1.206 | fit |
| LTAFDB_only | mundlak_burden_adjusted | 254 | 36 | 24 | 1.119 | 1.026 | 1.221 | 0.811 | 0.703 | 0.937 | — | — | — | fit |
| LTAFDB_only | patient_stratified | 254 | 36 | 24 | — | — | — | — | — | — | 1.154 | 1.065 | 1.250 | fit |

At six hours the all-cohort burden-adjusted within-patient HR is 1.076 (95% CI 1.008–1.149), while the between-patient HR is 0.818 (0.738–0.906). The within-patient estimate moves toward 1 after removing LTAFDB. Zenodo alone has only 11 density-defined patients in this reference sample, so its estimates are exploratory. Results across all windows, history-adjusted variants, and subsets are in `patient_stratified_robustness.csv`.
