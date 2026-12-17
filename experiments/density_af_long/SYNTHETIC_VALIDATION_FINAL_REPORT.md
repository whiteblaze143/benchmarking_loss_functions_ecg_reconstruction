# Synthetic validation report — qualification not complete

This file records the current evidence without certifying the full SAP. For individual requirements and remaining work see `SYNTHETIC_QUALIFICATION_LEDGER.csv`. For calibration cells see `SYNTHETIC_CALIBRATION_RECONCILIATION.csv`; the original simulation tables are preserved separately.

On December 17, 2026, `/home/mithunmanivannan/.venv/bin/python -m pytest -q` completed with 65 passing tests. These tests use synthetic arrays and data only. The user-authorized source structure inventory is a separate Stage A activity and did not calculate future AF burden or clinical outcomes.

For HC3, 18 of 27 simulation cells met the 500-pass conditional support requirement, and their reported null rejection and coverage fall within SAP tolerances. The nine severe-collinearity cells have only 17–61 gate-passing datasets, so their conditional calibration is not adequately characterized. Gates were not relaxed.

For the wild-bootstrap n=20 cells, the original 493/500 passing counts remain recorded. A separate fixed 50-attempt top-up per cell raised the combined passing counts to 543, with rejection rates 0.0534 and 0.0608. The investigator separately reported an SVD replication of HC3; its artifacts were not available for independent verification here.

Density checks include an independent grid oracle and analytic cases. Source-shaped synthetic fixtures cover missing waveform, synthetic quality rejection, invalid annotation, and no time compression. They cannot qualify the source's undocumented label semantics. A fixed-prefix synthetic fixture passes future waveform, quality, timestamp and annotation mutation; history isolation through the real source adapter, all SAP corner cases, and independent code review remain outstanding. No clinical qualification or patient outcome analysis is authorized by this report.
