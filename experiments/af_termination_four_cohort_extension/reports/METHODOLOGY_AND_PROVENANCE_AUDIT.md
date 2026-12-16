# Methodology, Causality, Provenance & Anti-Leakage Audit

- **Prior Reference Benchmarks:** `af_termination_survival_benchmark` (`SHA256SUMS` verified intact) and `zenodo_v6_viability_audit` (`SHA256SUMS` verified intact).
- **ZENODO Provenance Disclosure:** `AF_annotation` provisional mapping (`0 = non-AF, 1 = AF`) verified through 40-strip blinded adjudication sampling (`manifests/blinded_adjudication_sample_summary.csv`, strips kept strictly outside Git in `/data/.../four_cohort_extension_local/blinded_ecg_adjudication_sample/`). Prior aggregate outcome checks mean `ZENODO` is **held out from model development**, not outcome-blinded.
- **Anti-Leakage Controls:**
```
                    control_type                model                 arm                 metric  mean_val   sd_val                    expected
       outcome_permutation_10rep M03_RegDiscreteLogit     A6_Pers_Density       loco_macro_auroc  0.486009 0.020651                       ~0.50
within_cohort_density_perm_10rep M03_RegDiscreteLogit         A4_minus_A3 delta_loco_macro_auroc -0.001796 0.001530                       <=0.0
     prior_outcome_shuffle_10rep M03_RegDiscreteLogit         A5_minus_A3 delta_loco_macro_auroc -0.002316 0.008991                       <=0.0
   leaky_future_positive_control M03_RegDiscreteLogit A5_plus_future_rate       loco_macro_auroc  0.889517 0.000000 >>0.72_confirms_sensitivity
       outcome_permutation_10rep   M17_LogisticHazard     A6_Pers_Density       loco_macro_auroc  0.497881 0.019622                       ~0.50
within_cohort_density_perm_10rep   M17_LogisticHazard         A4_minus_A3 delta_loco_macro_auroc -0.010036 0.006211                       <=0.0
     prior_outcome_shuffle_10rep   M17_LogisticHazard         A5_minus_A3 delta_loco_macro_auroc -0.029493 0.015838                       <=0.0
   leaky_future_positive_control   M17_LogisticHazard A5_plus_future_rate       loco_macro_auroc  0.846903 0.000000 >>0.72_confirms_sensitivity
```
- **Automated Verification Suite (`25` checks):**
```
                                 test_id  passed                                                                          detail
              T01_baseline_counts_parity    True                                                        rows=5, max_abs_diff=0.0
              T02_baseline_cox_hr_parity    True                                                   rows=4, max_abs_diff=2.97e-07
             T03_baseline_m17_oof_parity    True                                                  rows=10, max_abs_diff=4.86e-07
          T04_holter_618_manifest_parity    True                                                            len=618, matched=618
                T05_zenodo_strict_counts    True                                                            n=116, pts=16, ev=84
                  T06_zenodo_tol5_counts    True                                                          n=175, pts=20, def=149
      T07_four_cohort_union_disjoint_pts    True                                                                  n=734, pts=217
     T08_record_id_prefix_disambiguation    True                                      unique_recording_id=232, unique_record=221
           T09_density_and_burden_bounds    True                                                      d_min=0.1303, d_max=1.0000
       T10_strict_f4_causality_invariant    True        resolved == term + nonterm <= prior_landmark_eps across all 734 episodes
                 T11_eb_prior_train_only    True                           train=(a0=0.456, b0=0.204) != full=(a=0.497, b=0.205)
 T12_zenodo_external_validation_complete    True                                            strict_rows=68, has_SurvivalPFN=True
                   T13_stage2_15_subsets    True                                                        unique_strict_subsets=15
                T14_stage3_50_partitions    True                                                      M17_parts=50, M23_parts=50
          T15_stage3_loco_and_refit_boot    True                                              loco_rows=44, max_refit_reps=200.0
                T16_stage4_15_grouped_cv    True                                                     M17_subsets=15, M23_15=True
                T17_stage5_128_ablations    True                                                                M03=128, M17=128
          T18_targeted_and_decomp_tables    True                                                             ta=95, td=30, da=28
                   T19_temporal_surfaces    True                                                  lb=7 (+72h n=9<15), lm=7, hz=9
T20_negative_controls_null_and_leaky_pos    True perm_auc=[0.486, 0.498], prior_shuf=[-0.0023, -0.0295], leaky_auc=[0.89, 0.847]
  T21_blocked_packages_explicitly_logged    True                                                             n_blocked_entries=3
       T22_blinded_40_ecg_strips_present    True                                                       csv_sum=40, local_pngs=40
       T23_locked_prior_sha256_unchanged    True                                                           3coh_rc=0, audit_rc=0
 T24_no_raw_or_patient_files_in_git_tree    True                                                              forbidden_files=[]
          T25_all_required_csvs_nonempty    True                                                          checked=30, missing=[]
```
