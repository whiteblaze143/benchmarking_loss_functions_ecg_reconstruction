# Clinical revision execution record

Completed 2026-12-19, isolated branch `feat/af-persistence-clinical-phenotype-ep`.

| Phase | Status | Evidence |
|---|---|---|
| 0–1 | Complete | Methodology response, matched cohort flow and locked denominators |
| 2–3 | Complete | Burden and density tables, matched Cox models, diagnostics, 300 patient refits |
| 4 | Complete | Comparison at 54 and 60 residual minutes, outcome transitions and censor-aware probabilities |
| 5 | Complete | Within–between, patient-stratified, past-only, cohort removal and patient influence |
| 6 | Complete | Six matched feature arms, two survival models, patient-disjoint Holter LOCO and 500 paired draws |
| 7 | Complete | Separate previously examined Zenodo assessment, Holter-trained prediction and supplementary corrected SurvivalPFN |
| 8 | Complete where supported | Seven lookbacks, strict and relaxed coverage, exact matched samples and direct joint coefficient comparisons; sparse fits marked unsupported |
| 9–10 | Complete | Four principal and three supplementary figures in PNG and PDF, ten reports |

## Reproduction

Run from this directory with the existing environment containing NumPy, pandas, lifelines, scikit-learn, PyTorch and Matplotlib. The private manifest and riskset paths are defined in `scripts/analyze.py`. The locked feature implementation and corrected evaluator are imported from the existing experiment directories.

```bash
python scripts/analyze.py primary
python scripts/heterogeneity.py holter
python scripts/measurement.py
python scripts/report.py
python scripts/analyze.py external
python scripts/heterogeneity.py zenodo
python scripts/zenodo_windows.py
python scripts/report.py all
python scripts/figures.py primary
python scripts/figures.py zenodo
```

Verification passed for the matched denominators (452 episodes/106 Holter patients; 101 episodes/11 Zenodo patients), six prediction arms for each model, both 300-draw nested refits per population, flow arithmetic, seven window lengths, all ten reports and four principal figures in both formats. All full-follow-up M1–M5 point fits completed without a captured convergence warning. No identifiers appear in the aggregate CSV schema. The locked original HRS and corrected audit paths were checked against baseline `b0f628fb` and had no changes.
