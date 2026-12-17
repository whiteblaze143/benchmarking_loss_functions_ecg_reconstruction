# Early AF ECG candidate measurements

The analysis assessed the first 30 seconds and each of six one-minute windows in 734 episodes with strict six-hour prior history. Waveform extraction and all filtering and template construction were confined to each window. The released QRS annotations were compared with a window-specific detector in LTAFDB, SHDB and Zenodo. For IRIDIA, independent detections in the two ECG channels were compared.

A window passed the provisional automatic checks when QRS agreement was at least 0.90 with median matched timing within 25 ms, both template methods passed their spectral checks, and their estimates differed by at most 0.25 Hz. Two-channel windows also required both channels to pass and agree within 0.5 Hz. These thresholds follow the synthetic evaluation and remain provisional.

| Cohort | Episodes | First-minute candidates passing checks | Episodes with early-to-late candidate trajectory |
| --- | ---: | ---: | ---: |
| IRIDIA | 226 | 42 | 22 |
| LTAFDB | 255 | 26 | 23 |
| SHDB | 137 | 16 | 15 |
| Zenodo | 116 | 64 | 67 |

A trajectory requires at least three accepted one-minute windows, including one in the first two minutes and one in the last two minutes. Counts for a given patient can include multiple episodes. Source QRS comparisons are not independent clinical adjudication, and IRIDIA uses cross-channel detector agreement without an independent QRS reference in this analysis.

The synthetic controls showed occasional false acceptance even for the template methods. Candidate rates and trajectories therefore remain exploratory. Blinded review, QRS accuracy against an independent reference, and quality-selection analysis are required before evaluating the incremental prognostic value of atrial frequency. Patient-linked candidate values are stored outside Git with owner-only permissions.

The public trajectory support table suppresses candidate-rate change and slope medians in subgroups with fewer than five patients. Counts remain for the eligibility audit. Earlier Git revisions contained unsuppressed small-group medians; this correction does not remove them from repository history. The descriptive selection audit and its patient-clustered outcome comparison are now in `EARLY_ECG_SELECTION_AUDIT.md`; blinded review and selection-adjusted prediction remain outstanding.
