# Raw-annotation eligibility and reconciliation

`RAW_ELIGIBILITY_FLOW.csv` and `RAW_TEMPORAL_SELECTION_MATRIX.csv` apply the same inventory and temporal eligibility code as the canonical outputs to independently loaded raw rhythm annotations. The staged patient-level intervals are held at `outputs/audit_v2/raw_timeline_for_inventory.parquet`, a link to private local storage. No ECG or PPG waveforms were downloaded for this inventory. IRIDIA per-file calibration exclusions are marked as unknown, and AFL/AT/SVTA are mapped as non-AF in this raw analysis.

At six minutes and six hours, the raw matrix reproduces the prior raw-analysis denominators exactly: IRIDIA 200 episodes / 117 patients with 133 undefined densities; LTAFDB 332 / 46 with one undefined density; and SHDB 138 / 43 with 19 undefined densities. The aggregate totals are 670 eligible episodes, 206 patients and 153 undefined-density episodes. The same cell in the beat-harmonized canonical inventory is 618 episodes, 201 patients and 166 undefined-density episodes.

| Source and cohort | Known-onset AF segments at most six minutes | Eligible episodes over six minutes with complete six-hour history | AF following unknown rhythm or gap |
| --- | ---: | ---: | ---: |
| IRIDIA raw / canonical | 89 / 89 | 200 / 226 | 50 / 24 |
| LTAFDB raw / canonical | 6,841 / 2,890 | 332 / 255 | 42 / 42 |
| SHDB raw / canonical | 600 / 558 | 138 / 137 | 22 / 22 |

The source populations use different rhythm and observation handling. The locked benchmark's beat-level harmonization merges or removes short AF fragments; the raw parser does not. The raw IRIDIA rule uses the separately audited per-file calibration exclusions rather than the legacy adapter's accumulated initial exclusion. These differences can alter onsets, historical coverage and event classification. They should not be interpreted as direct evidence that every difference is caused by one rule; the episode-level joins and calibration overlap checks are in `outputs/audit_v2/baseline_reconciliation.csv` and `iridia_calibration_overlap.csv`.

Both inventories count annotations rather than clinically adjudicated AF termination, and the categories contain overlapping patients. The raw onset-after-unknown count is 114 versus 88 in the canonical timeline; neither count alone identifies how many episodes were already in AF at the beginning of monitoring. Validation checked all 360 raw matrix rows for event/censor arithmetic and checked the locked raw six-minute, six-hour cell against `exp1_denominators_missingness_audit.csv`. The inventory does not yet cover alternative atrial tachycardia mappings, frozen sustained endpoints or whole-trajectory bridging.

Reproduce by staging the local source intervals with `stage_raw_timelines.py`, then running `eligibility_flow.py` and `temporal_selection_matrix.py` on the staged private parquet. The staging inputs were `outputs/audit_v2/iridia_real_bundle`, `/data/mithunmanivannan/datasets/shdb_af`, and `/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference`; `outputs/audit_v2/raw_inventory_staging.log` records the completed count. Patient-level data must remain local.
