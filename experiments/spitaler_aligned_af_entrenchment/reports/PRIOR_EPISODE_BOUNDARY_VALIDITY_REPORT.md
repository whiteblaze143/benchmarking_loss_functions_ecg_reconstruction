# Prior Episode Boundary Validity & Full-History Confirmed Recovery Audit

Rather than trusting the window-limited `exact_last_af_dur_sec` and 6h-imputed `w6h_recency_sec` uncritically, Step 1 reconstructed full causally available recording boundaries for all `734` episodes (`618` without Zenodo).

```
          subset                                metric  n_episodes  pct_of_subset  n_patients
  4Cohort_Pooled         boundary::complete_both_known         598      81.471390         140
  4Cohort_Pooled                 boundary::no_prior_af         118      16.076294         110
  4Cohort_Pooled boundary::left_censored_onset_unknown          18       2.452316          17
  4Cohort_Pooled      recency::w6h_imputed_no_af_in_6h         181      24.659401         137
  4Cohort_Pooled     recency::confirmed_term_gt_6h_ago          63       8.583106          49
  4Cohort_Pooled recovery::has_intervening_unknown_gap           3       0.408719           3
3Cohort_NoZenodo         boundary::complete_both_known         491      79.449838         127
3Cohort_NoZenodo                 boundary::no_prior_af         110      17.799353         102
3Cohort_NoZenodo boundary::left_censored_onset_unknown          17       2.750809          16
3Cohort_NoZenodo      recency::w6h_imputed_no_af_in_6h         166      26.860841         128
3Cohort_NoZenodo     recency::confirmed_term_gt_6h_ago          56       9.061489          44
3Cohort_NoZenodo recovery::has_intervening_unknown_gap           0       0.000000           0
          IRIDIA         boundary::complete_both_known         120      53.097345          58
          IRIDIA                 boundary::no_prior_af          96      42.477876          88
          IRIDIA boundary::left_censored_onset_unknown          10       4.424779           9
          IRIDIA      recency::w6h_imputed_no_af_in_6h         146      64.601770         109
          IRIDIA     recency::confirmed_term_gt_6h_ago          50      22.123894          39
          IRIDIA recovery::has_intervening_unknown_gap           0       0.000000           0
          LTAFDB         boundary::complete_both_known         251      98.431373          34
          LTAFDB boundary::left_censored_onset_unknown           3       1.176471           3
          LTAFDB                 boundary::no_prior_af           1       0.392157           1
          LTAFDB      recency::w6h_imputed_no_af_in_6h           1       0.392157           1
          LTAFDB     recency::confirmed_term_gt_6h_ago           0       0.000000           0
          LTAFDB recovery::has_intervening_unknown_gap           0       0.000000           0
            SHDB         boundary::complete_both_known         120      87.591241          35
            SHDB                 boundary::no_prior_af          13       9.489051          13
            SHDB boundary::left_censored_onset_unknown           4       2.919708           4
            SHDB      recency::w6h_imputed_no_af_in_6h          19      13.868613          18
            SHDB     recency::confirmed_term_gt_6h_ago           6       4.379562           5
            SHDB recovery::has_intervening_unknown_gap           0       0.000000           0
          ZENODO         boundary::complete_both_known         107      92.241379          13
          ZENODO                 boundary::no_prior_af           8       6.896552           8
          ZENODO boundary::left_censored_onset_unknown           1       0.862069           1
          ZENODO      recency::w6h_imputed_no_af_in_6h          15      12.931034           9
          ZENODO     recency::confirmed_term_gt_6h_ago           7       6.034483           5
          ZENODO recovery::has_intervening_unknown_gap           3       2.586207           3
```
