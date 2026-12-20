# Canonical source-to-analysis inventory

`ELIGIBILITY_FLOW.csv` counts AF segments in the saved beat-harmonized three-cohort rhythm timeline. Categories are mutually exclusive for segments. Patients can contribute to several categories, so patient counts must not be added across rows. Cohort recording and patient counts and total timeline hours are repeated for convenience. Timeline hours include intervals labeled unknown and are not hours of fully interpretable ECG.

An observed onset requires a contiguous preceding non-AF interval. A segment at the first timeline row is classified separately from one after unknown rhythm, another rhythm, or a gap. The saved canonical timelines contain zero AF segments as the first timeline row and 88 AF segments after unknown rhythm or a gap. Zero first-row AF does not imply that no patient was already in AF at the beginning of monitoring. Initial calibration or unknown intervals can obscure that distinction.

For known onsets longer than six minutes, the flow distinguishes insufficient time or coverage, unknown rhythm in the six-hour history, no prior AF, one prior AF segment, and multiple prior AF segments. Event means a contiguous transition to annotated non-AF. It does not establish sinus rhythm or spontaneous termination. A recording boundary or unknown rhythm after AF is counted as censored.

The eligible categories sum to 618 episodes, matching the six-minute and six-hour cell of `TEMPORAL_SELECTION_MATRIX.csv`. Counts and event/censor totals were checked against this matrix and internal arithmetic. This inventory does not yet reconcile raw annotations or intervention data and does not classify signal quality beyond the timeline's unknown-rhythm label.

Run from the rigorous-audit checkout using `/home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/eligibility_flow.py /data/mithunmanivannan/datasets/zenodo_23921320/final_clinical_inference_local/canonical_timelines.parquet experiments/af_temporal_statistical_validity_audit/ELIGIBILITY_FLOW.csv`.
