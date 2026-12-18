# Draft query for the Zenodo v6 data authors

Subject — Beat-level AF annotation timing and quality in Zenodo record 23921320

The AF annotation polarity has been confirmed from RR physiology and ECG-strip review across all 39 files: `AF_annotation` 0=non-AF and 1=AF. We are using the ECG and beat-level annotations from version 6 to study annotated AF-to-non-AF transitions. Could you clarify whether element i applies from `QRSindex[i]` to `QRSindex[i+1]`, to a beat, or to a different interval? How are onset and offset timestamps assigned relative to the first labeled beat, and are boundaries annotated separately?

How are missing values used? We are especially interested in whether they mark noise, unavailable annotation, poor ECG quality, or an unclassified rhythm.

Are atrial flutter, other atrial tachycardias, ectopy, and unusable ECG represented in the public `AF_annotation` vector or in a separate reference? If they were collapsed into the binary field, could you clarify how they are represented?

If a v6 data dictionary or example of aligned ECG, QRS indices, and interval labels is available, we would appreciate a link.

This draft has not been sent.
