# Questions for the Zenodo dataset authors

Draft for investigator review. No message has been sent.

We are examining the ECG files from Zenodo v6 (DOI 10.5281/zenodo.23921320). We would be grateful for clarification of the reference annotations and timing:

1. What do `AF_annotation` values 0, 1 and NaN mean? Does 0 mean a clinically reviewed non-AF rhythm, and are atrial flutter or atrial tachycardia separate from AF?
2. There is one fewer AF annotation than QRS indices. Does annotation i apply to the interval from QRS i to QRS i+1, to a beat, or to another interval? How are rhythm changes located between beats?
3. Are `QRSindex` values one-based MATLAB sample indices or zero-based indices? Does the first sample correspond exactly to the start of `ECG`?
4. What, if anything, can be inferred about reference rhythm before the first detected QRS and after the last? Is continuous annotation coverage documented in these boundary regions?
5. How are noisy ECG, electrode-contact loss, unidentifiable rhythm, and extended periods without detected QRS represented? Are there additional quality or annotation-validity flags? Does an AF code remain valid across a long RR interval?
6. Are NaN-filled ECG samples always unobserved recording gaps? Are there additional gap or clock discontinuity indicators? Do `recording_startday` and `recording_starttime` describe an absolute, continuously measured ECG clock?
7. Is the effective ECG sampling rate available for each file, or should the nominal 500 Hz be used? Are there corrections for device clock drift?

We will treat unclear intervals as unknown and will not assign clinical meaning to an observed code without documentation or clarification.
