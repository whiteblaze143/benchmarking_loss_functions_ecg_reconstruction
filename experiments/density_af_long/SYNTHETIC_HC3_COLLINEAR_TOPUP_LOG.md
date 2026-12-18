# HC3 collinear-cell calibration supplement

**Purpose:** preserve a post-hoc supplementary run on the nine setting-2 HC3 cells. It used the same data-generating process and support gate, but it was not part of the frozen 2,000-attempt-per-cell design and was not approved by a dated SAP amendment. It must not be counted as closing the SAP 11E calibration gate.

## Run record

- Command: `/home/mithunmanivannan/.venv/bin/python experiments/density_af_long/scripts/synthetic_calibration_collinear_topup.py`
- Input: `synthetic_simulation_reconciled.csv` and `frozen_config.yaml`; synthetic data only.
- Setting 2 remained `(c=0.9, sd=0.04, atom=0)`. The gate was `gate.feasibility` from `scripts/02_build_blinded_manifest.py` and the frozen thresholds.
- Supplement seeds were fixed before this run: 20261251–20261259, one per `(n, true_effect)` cell. The loop stopped only when the cell reached `500 - original valid count`, or at a 100,000-attempt cap. No stopping decision used coverage, rejection, bias, or any outcome statistic. Even though stopping depended only on replicate count, the run was added after seeing the original under-support and does not alter the frozen SAP result.
- The run made 319,787 additional attempts in 195.3 seconds. All nine cells met their predetermined valid-replicate target; there were zero gate disagreements and zero invalid-fit failures. The original CSV was read-only and remains unchanged.

## Supplementary descriptive check (not SAP qualification)

If original and supplementary replicates are pooled descriptively, the nine setting-2 cells each contain 500 valid draws. The resulting coverage point estimates range from 0.942 to 0.966, and the three null-effect rejection estimates range from 0.038 to 0.058. These are supplementary point estimates only. The original prespecified 2,000-attempt run still has 17–61 passing replicates in setting 2, below SAP 11E's 500-replicate requirement. Alternative-effect rejection rates are not calibration acceptance criteria.

An independent aggregation check recomputed the pooled descriptive valid counts, coverage, null rejection, MCSE, and point-estimate thresholds directly from the preserved original table and the supplementary table; it agreed with the combined file. The combined file marks these values as supplementary and not counted toward SAP 11E. The qualification summary reports the prespecified run separately and retains all nine under-supported cells.

## Review and remaining qualification

Protocol-compliance and statistical-rigor checks in this run were self-reviews. The supplement does **not** close the SAP simulation-count shortfall and does not replace independent review of the simulation/gate implementation, source-adapter qualification, remaining SAP corner-case checks, or investigator sign-off. Do not use it to claim protocol qualification unless the investigator records a dated amendment. It does not authorize clinical outcome analysis or establish real-cohort power.

Reproduce the supplement with the command above. Recreate the combined summary with `/home/mithunmanivannan/.venv/bin/python experiments/density_af_long/scripts/06_report.py`.
