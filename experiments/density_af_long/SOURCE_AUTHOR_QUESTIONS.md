# Questions for the Zenodo dataset authors

Draft for investigator review. No message has been sent.

We are examining the ECG files from Zenodo v6 (DOI 10.5281/zenodo.23921320). The AF annotation polarity has been confirmed from RR physiology and ECG-strip review across all 39 files: `AF_annotation` 0=non-AF and 1=AF. We would be grateful for clarification of the remaining annotation and timing details:

1. There is one fewer AF annotation than QRS indices. Does annotation i apply to the interval from QRS i to QRS i+1, to a beat, or to another interval? How are rhythm changes located between beats?
2. Are `QRSindex` values one-based MATLAB sample indices or zero-based indices? Does the first sample correspond exactly to the start of `ECG`?
3. What, if anything, can be inferred about reference rhythm before the first detected QRS and after the last? Is continuous annotation coverage documented in these boundary regions?
4. How are noisy ECG, electrode-contact loss, unidentifiable rhythm, and extended periods without detected QRS represented? Are there additional quality or annotation-validity flags? Does an AF code remain valid across a long RR interval?
5. Are NaN-filled ECG samples always unobserved recording gaps? Are there additional gap or clock discontinuity indicators? Do `recording_startday` and `recording_starttime` describe an absolute, continuously measured ECG clock?
6. Is the effective ECG sampling rate available for each file, or should the nominal 500 Hz be used? Are there corrections for device clock drift?

We treat intervals without supported labels as unknown and do not infer separate rhythm classes or signal quality from the confirmed binary AF label.
