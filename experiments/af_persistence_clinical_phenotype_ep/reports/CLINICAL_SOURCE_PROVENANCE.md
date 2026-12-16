# Clinical metadata linkage and timing

The local SHDB-AF 1.0.1 AdditionalData.csv matches the SHA-256 of the official source. Its 45 fields cover 128 recordings from 122 unique subjects. Ninety-eight recordings have rhythm annotations. The other 30 have clinical metadata and are included only in the source description. All 46 SHDB recordings contributing six-minute landmark episodes linked to the source by Data_ID, and the recording-to-Subject_ID mapping matched the analysis patient key. [SHDB-AF documentation](https://physionet.org/content/shdb-af/1.0.1/README.md)

The IRIDIA v1.0.1 file contains 167 recordings from 152 subjects and 11 source fields, including age, sex and recording time. All 133 recordings with landmark episodes matched on both recording and patient identifiers. The audited LTAFDB release contains 84 records and no patient-linkable clinical fields in the local WFDB headers. LTAFDB uses recording identifiers as the patient grouping unit in this cascade. [IRIDIA source release](https://zenodo.org/records/8405941) · [LTAFDB documentation](https://physionet.org/content/ltafdb/1.0.0/)

## Timing relative to Holter monitoring

Of 128 SHDB records, 79 had echocardiography before the Holter date, 15 on the same date, 31 afterward, and 3 had no echo date. The date alone cannot order same-day events. First ablation dates preceded Holter in 41 records and followed it in 20. All 69 populated first-diagnosis dates followed the recorded Holter date, so the field requires source clarification before prospective use. Pacemaker placement after monitoring and potentially target-derived AF subtype are flagged separately.

The Zenodo timing audit classifies clinical assessments and medication fields with undocumented timing as retrospective context. The provenance table retains all recovered fields, with date-dependent variables flagged for temporal filtering before any model fit.

## Selection into rolling 48-hour density

The 16 Zenodo patients contributing rolling 48-hour density at at least 95% coverage had a mean age of 59.1, median BMI of 31.1, and four were women. The corresponding full-cohort values were 60.6, 29.4, and 15 of 39. Heart failure was documented in 8 of 15 patients with ascertainable status in the 48-hour subset and 16 of 35 in the full cohort. These are descriptive selection differences based on overlapping samples.

The cascade reports patient and recording denominators through annotation, known onset, six-minute landmark, history availability, rolling density, fixed baseline and repeated later episodes. Blood-pressure and treatment selection comparisons, prospective adjudication, and the electrophysiology eligibility stage remain pending.
