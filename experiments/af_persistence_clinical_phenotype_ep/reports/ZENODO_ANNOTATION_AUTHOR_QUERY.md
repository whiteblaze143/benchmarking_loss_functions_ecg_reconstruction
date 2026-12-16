# Draft query for the Zenodo v6 data authors

Subject — Beat-level AF annotation definitions in Zenodo record 23921320

We are using the ECG and beat-level annotations from version 6 to study annotated AF-to-non-AF transitions. Could you confirm the meanings of values 0 and 1 in AF_annotation, and whether element i applies from QRSindex[i] to QRSindex[i+1] or to a different interval?

How are missing values used? We are especially interested in whether they mark noise, unavailable annotation, poor ECG quality, or an unclassified rhythm.

Are atrial flutter, other atrial tachycardias, ectopy, and unusable ECG represented in the public AF_annotation vector or in a separate reference? If they were collapsed into the binary field, could you clarify which code they receive?

Finally, are onset and offset timestamps assigned to the first labeled beat, or did reviewers annotate boundaries separately? If a v6 data dictionary or example of aligned ECG, QRS indices, and interval labels is available, we would appreciate a link.

This draft has not been sent.
