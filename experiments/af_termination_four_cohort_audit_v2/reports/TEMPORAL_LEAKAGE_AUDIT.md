# Priority 1 — Temporal Leakage, Availability Ledger & Future-Truncation Audit

All `734` episodes matched the reconstructed causal episode-availability ledger (`episode_feature_availability_ledger.parquet`, stored locally outside Git). All 9 edge-case checks passed with `0.0` / `<= 1e-10` feature and prediction differences under strict future truncation at landmark $t_L$ and future annotation perturbation:
```
                               edge_case              episode_id  max_feat_diff_future_truncation  max_feat_diff_future_perturbation  pred_diff_truncation  pred_diff_perturbation  passed
               01_first_eligible_episode IRIDIA:record_000:r0001                              0.0                                0.0                   0.0                     0.0    True
       02_overlapping_prediction_horizon        ZENODO:026:r0070                              0.0                                0.0                   0.0                     0.0    True
     03_prior_censored_before_resolution        ZENODO:026:r0070                              0.0                                0.0                   0.0                     0.0    True
          04_prior_persisting_beyond_60m IRIDIA:record_000:r0002                              0.0                                0.0                   0.0                     0.0    True
        05_zenodo_multiepisode_with_gaps        ZENODO:013:r0005                              0.0                                0.0                   0.0                     0.0    True
              06_multi_recording_patient          SHDB:036:r0014                              0.0                                0.0                   0.0                     0.0    True
             07_high_depth_gt10_resolved        LTAFDB:112:r0678                              0.0                                0.0                   0.0                     0.0    True
                   08_zero_historical_af IRIDIA:record_000:r0001                              0.0                                0.0                   0.0                     0.0    True
09_horizon_2h_and_lookback_12h_causality               ALL_n=734                              0.0                                0.0                   0.0                     0.0    True
```
