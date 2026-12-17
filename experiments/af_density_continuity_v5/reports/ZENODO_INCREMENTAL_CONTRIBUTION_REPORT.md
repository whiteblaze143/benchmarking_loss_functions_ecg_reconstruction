# Incremental contribution of Zenodo training data

**Status: blocked; no new analysis performed.**

## Target experiment

Compare an original-cohort-only training run with the same pipeline trained on original cohorts plus Zenodo. Keep the model, tuning budget, preprocessing, patient grouping, random seeds, stopping rule, and original cohort-held-out test patients fixed. Report paired changes in the prespecified test metric and calibration, with cohort-specific results. No Zenodo record may enter a test fold.

## Current gate

The Zenodo v6 annotation dictionary, AF/flutter meanings, beat-label interval orientation, recording-edge coverage, long-RR validity, quality flags, and effective record timebase are unresolved in the source review. The real-record adapter still refuses conversion. Synthetic qualification is incomplete, and independent review and investigator sign-off have not been recorded. The supplied subject-characteristics table has been read and logged; that does not satisfy the gate.

Existing Zenodo internal-CV results are not a matched incremental-training comparison and remain provisional. They are not reported as evidence for this question. No patient-level Zenodo access or outcome analysis is authorized by the present plan.
