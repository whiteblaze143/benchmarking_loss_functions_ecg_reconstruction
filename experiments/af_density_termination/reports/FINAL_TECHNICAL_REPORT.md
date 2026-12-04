# AF density and termination · interim technical report

This report indexes the completed initial run. The broader protocol remains in progress. This update adds alternative rhythm definitions, censoring-aware curves, cohort-held-out evaluation and author-code benchmarking.

| Experiment | Executed analysis | Evidence |
|---|---|---|
| E01 | Physical-clock density and saturation across window lengths, 12 real rhythm timelines across all three cohorts | [Distributions](../tables/density_distribution_by_cohort.csv), [atlas](../figures/six_hour_rhythm_atlas.pdf), [source rows](../tables/atlas_sources.csv) |
| E02 | Same-window annotation offset and documented sinus transition rates, with within-cohort burden strata and patient-bootstrap intervals where supported | [Rate analysis](../tables/density_rates_by_burden.csv), [patient averages](../tables/patient_weighted_six_hour_rates.csv) |
| E03 | Pre-onset eligibility at 1, 3, 6 and 12 hours, matched-sample Cox analyses, within-between checks, internal one-hour grouped validation | [Eligibility](../tables/onset_aligned_eligibility_full.csv), [models](../tables/termination_survival_models.csv), [checks](../tables/primary_survival_checks.csv), [grouped validation](../tables/patient_grouped_validation.csv) |
| E04 | 6-, 30-, 60- and 120-minute landmarks, recent versus pre-onset feature summaries and 30-minute landmark next-hour adjusted estimates | [Landmark support](../tables/landmark_support.csv), [fixed-horizon models](../tables/fixed_horizon_models.csv) |
| E05 | Reinitiation follow-up censored at unknown rhythm or recording end, recurrence counts at 30 s to 1 h and six-minute models including the documented-sinus subset | [Recurrence support](../tables/recurrence_support.csv), [fixed-horizon models](../tables/fixed_horizon_models.csv) |
| E06 | Paired-window analysis, annotation variants and unknown interval assignments in six-hour windows, high-coverage long-window sensitivity, repeat-recording inventory | [Window sensitivity](../tables/density_window_sensitivity.csv), [annotation sensitivity](../tables/density_annotation_sensitivity.csv), [unknown interval assignments](../tables/density_uncertainty_bounds.csv), [longer windows](../tables/long_window_coverage_sensitivity.csv), [repeated recordings](../tables/repeated_recording_density.csv) |

## Provenance and clinical review

Source files came from the frozen ENTRENCH-AF run `run_20261128T042010Z_cc84d8b0`. Its source rows identify `cc84d8b0`. The repository HEAD checked during this work was `22e1a6ec`, with new experiment scripts in the working tree. The legacy and vectorized continuous density calculations agreed on 390 generated fixtures. Seven fixtures were also checked against an independent numerical integration. [Input hashes](../quality_control/input_hashes.json) · [Numerical check](../quality_control/density_reference_validation.csv) · [Dataset inventory](../tables/dataset_inventory.csv)

The 48-case clinical packet uses ECGs from different patients. Reviewers receive anonymous strips and a blank form. The analyst key contains linkage fields and the selection strata for internal use. [Blinded packet](../clinical_review/blinded_transition_strips.pdf) · [Blank form](../clinical_review/blank_reviewer_form.csv)

## Work still open

- Complete the detailed literature registry. The [targeted comparison](../literature/methodological_summary.md) records the author-code benchmark and convention differences.
- Extend survival diagnostics, rhythm-tier sensitivity beyond the completed onset, primary landmark and six-minute recurrence comparisons beyond the completed elapsed-duration checks. Cohort-held-out discrimination and calibration now cover four supported horizons from six minutes to two hours. Six-hour support was sparse in all three cohorts. The [onset rhythm checks](../tables/onset_rhythm_sensitivity.csv), [conditional event curves](../tables/conditional_termination_and_recurrence_km.csv) and [external one-hour estimates](../tables/leave_one_cohort_out_ipcw.csv) are available.
- Finish the remaining figure and quality-control set. Clinical reviewer labels require actual clinician assessment.

[Summary for Chris](CHRIS_MEETING_SUMMARY.md) · [Feasibility verdict](FEASIBILITY_VERDICT.md) · [Claims](CLAIM_REGISTRY.md)

[Annotation definitions](../quality_control/annotation_definition_report.md) · [High-burden model check](../tables/high_burden_one_hour_sensitivity.csv)

The same 48 case IDs now have both a [blinded transition packet](../clinical_review/blinded_transition_strips.pdf) and a [context packet with source timelines and ECGs](../clinical_review/context_and_transition_strips.pdf). The context packet covers the sampled observed offsets. A [12-case supplement](../clinical_review/supplement/blinded_transition_strips.pdf) adds separate patients across six prespecified strata, including censored persistence. [Supplemental context](../clinical_review/supplement/context_and_transition_strips.pdf) and a [blank reviewer form](../clinical_review/supplement/blank_reviewer_form.csv) are available.

[Figure-to-data index](../quality_control/figure_sources.csv) · [Density validation report](../quality_control/density_validation_report.md) · [Nested Cox and baseline comparison](../tables/onset_nested_model_comparison.csv)
