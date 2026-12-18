# Zenodo v6 annotation mapping

**Confirmed AF-label polarity:** `AF_annotation == 0` means non-AF and `AF_annotation == 1` means AF. This mapping was checked across all 39 ECG files using beat-to-beat RR irregularity, within-patient comparisons, and ECG-strip review. The investigator authorized its use, and subsequent exploratory analyses use this mapping.

## Operational handling

- Code 0: non-AF.
- Code 1: AF.
- Missing annotation, NaN waveform, recording-edge intervals, and unsupported long RR intervals: unknown; these are not recoded as non-AF in the strict analysis.
- The interval timeline assigns labels between adjacent QRS indices according to the established analysis convention.
- QRS conversion uses one-based indices and nominal 500 Hz, as used in the mapped timeline.

Other measurement details—such as flutter/atrial tachycardia categorization, validity during noise or long RR intervals, recording-edge support, and multiday clock drift—are separate limitations and should be described only when relevant to an analysis.

The empirical polarity check is not a new clinical re-adjudication. DENSITY-AF-LONG qualification still depends on its separate synthetic qualification, implementation review, and sign-off gates; these gates concern the study pipeline and do not change the confirmed AF-label polarity.
