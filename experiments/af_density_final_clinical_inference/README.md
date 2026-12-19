# Final AF density clinical inference

Start with the [investigator numerical summary](reports/INVESTIGATOR_NUMERICAL_SUMMARY.md), [evidence matrix](reports/FINAL_AF_DENSITY_EVIDENCE_MATRIX.md), [primary absolute probability report](reports/02_ABSOLUTE_TERMINATION_PROBABILITIES.md), and [HRS candidates](reports/HRS_SUBMISSION_GUIDANCE.md). The primary cohort is IRIDIA-AF, LTAFDB and SHDB-AF (329 monitored patients, 452 density-defined episodes from 106 patients). Vilnius is assessed separately. This project is a post-hoc clinical-methodological extension of the locked study.

The analysis code imports the locked feature extraction and corrected survival scoring modules. Private datasets and cached episode-level tables are accessed from the existing local source locations. Patient-specific influence rows and raw rhythm timelines stay under `final_clinical_inference_local` outside Git. Public tables contain aggregate results.

The [analysis plan](ANALYSIS_PLAN.md) records the prespecified post-hoc estimands and [tracker](EXPERIMENT_TRACKER.md) records completion. `SHA256SUMS` verifies the delivered files; `manifests/OUTPUT_MANIFEST.md` lists artifacts and roles. See [reproduction](manifests/REPRODUCTION.md) for commands, evaluation-population conventions and known inherited checksum differences.
