# SHDB rhythm-label provenance concern

The [SHDB-AF v1.0.1 source documentation](https://physionet.org/content/shdb-af/1.0.1/) describes `(N` as other rhythms, such as sinus rhythm, that were not labeled; it does not certify all such intervals as sinus rhythm. Its [ANNOTATORS](https://physionet.org/content/shdb-af/1.0.1/ANNOTATORS) file distinguishes reference rhythm annotations (`atr`) from unaudited beat detections (`qrs`).

In the existing `experiments/entrench_af/scripts/01_build_canonical_timelines.py`, `_map_rhythm` maps `nat == "N"` to `CONFIRMED_SINUS_N` without receiving a cohort argument. Its stage 2 subsequently selects that class for a purported confirmed-sinus continuity tier. If the upstream SHDB intervals contain native `N` labels in that form, that classification is broader than the source definition. The actual affected rows and downstream numerical consequences have **not** been assessed in this audit. Prior reports using the class require targeted provenance review before their SHDB-specific confirmed-sinus conclusions are relied on.

This is a code-and-documentation inconsistency, not evidence that a particular patient was misclassified. We have not modified any frozen analysis or performed patient-level reanalysis. For the new investigation, SHDB `(N` is not sufficient evidence of sinus rhythm; independently supported verification would be necessary.

The same stage 2 loader reads LTAFDB `.atr` symbols but retains only their timestamps (`02_harmonize_runs.py`, `_load_beat_times_sec`); it does not retain the A/V ectopic morphology class. The existing harmonized timing artifact therefore cannot stand in for native beat-type annotations.
