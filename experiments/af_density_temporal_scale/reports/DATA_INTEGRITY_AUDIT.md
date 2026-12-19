# Risk-set integrity audit

Audit run on 74 private risk-set files. Patient-level files remain in the protected Zenodo data area; this report contains only counts and structural checks.

- Unique episode IDs: checked within each risk set.
- Time origin: landmark equals onset plus L; each current episode remains active at L.
- Residual duration: equals episode duration minus L.
- History coverage: strict sets contain no unknown time; relaxed sets contain at most 5%, 2.78%, or 1% unknown time according to their threshold.
- Known and unknown rhythm times sum to each full historical window.
- Density domain: defined values lie between 0 and 1, including the single-run ceiling of 1; zero and complete AF burden have undefined density.
- Horizon status: termination by H, censoring before H, and resolved control partition each risk set.

**Result:** 74/74 risk sets passed every check; 0 risk sets had at least one failed check. Per-risk-set counts and individual check outcomes are in `../results/riskset_integrity_audit.csv`.
