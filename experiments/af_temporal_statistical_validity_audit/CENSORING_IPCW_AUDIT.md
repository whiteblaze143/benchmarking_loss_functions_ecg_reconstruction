# Censoring and IPCW audit — interim findings

The event is a transition to annotated non-AF. Recording end, unknown rhythm, or inability to confirm the sustained endpoint can end observation. Intervention timing is not established in these tables, so spontaneous conversion cannot be identified solely from these event labels. Conditional independence of censoring from unobserved outcomes is not testable from the reported weight distribution.

## Independent metric replay

`censoring_weights.py` independently estimates cohort-specific censoring Kaplan–Meier curves from the saved evaluation follow-up, with censoring coded as `1 - terminated`. It uses the left limit for events and for censoring exactly at the horizon, and the right limit for controls observed beyond it. A deterministic tied event/censoring example at the horizon passed with weights 1, 1, and 1.5. This check covers the stated tie convention, not every possible time or censoring mechanism.

For the immediate one-hour endpoint and the sustained-30-second endpoint at one, two, four, and six hours, the independent evaluator reproduced all 30 per-cohort logistic AUROC and standard Brier results for the conventional-history and history-plus-prior-outcome models. Maximum absolute discrepancies were below 6e-16. The separate earlier audit documents the original horizon-truncation error and corrected implementation in `experiments/af_termination_four_cohort_audit_v2/reports/IPCW_IMPLEMENTATION_AUDIT.md`.

## Observed weight support

Across the checked cohort and horizon combinations, censoring survival at the horizon ranged from 0.653 to 1.000 and the largest observed evaluation weight was 1.532. At the sustained six-hour horizon, it was 0.739 for IRIDIA, 0.653 for LTAFDB and 0.676 for SHDB. Changing the survival floor from 0.001 to 0.05 did not change any checked weight, AUROC or Brier score. `CENSORING_WEIGHT_SUMMARY.csv` contains the cohort counts, weight maxima and episode-weight effective sample sizes. These effective sample sizes describe unequal weights across episodes, not independent patient sample sizes.

The weight inspection does not test informative censoring. It also does not include covariate-dependent censoring models, patient-level censoring curves, uncertainty for censoring survival, calibration curves, or simulations of informative censoring. Those investigations remain pending. The saved predictions are held fixed for this replay; no training models were refit.

Run with `PYTHONPATH=experiments/af_density_rigorous_audit_v2 /home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/censoring_weights.py outputs/audit_v2 experiments/af_temporal_statistical_validity_audit/CENSORING_WEIGHT_SUMMARY.csv` from the rigorous-audit checkout.
