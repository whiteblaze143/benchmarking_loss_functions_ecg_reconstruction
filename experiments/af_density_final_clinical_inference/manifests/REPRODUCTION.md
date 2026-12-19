# Reproduction and source provenance

Baseline commit `bfa51e5a`. The analysis runs in a separate worktree and branch, using the local Python environment with NumPy, pandas, scikit-learn, SciPy, lifelines, Numba, statsmodels, PyTorch, Matplotlib and Pillow. The original `af_density_clinical_revision` and `af_termination_four_cohort_audit_v2` implement the reference estimands and corrected scoring. Timeline source is the existing private canonical entrench AF freeze under the original project; Zenodo and riskset source locations are defined in `scripts/common.py` and `scripts/timelines.py`. The new reconstructed private feature cache lives under the Zenodo dataset directory, not this repository. No future-burden analysis is accessed.

From the experiment directory, run `python` using the project environment and set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` for parallel execution. The Python executable used locally was `/home/mithunmanivannan/.venv/bin/python`.

```bash
python scripts/timelines.py
python scripts/absolute_probabilities.py --population holter --draws 5000 --workers 4
python scripts/absolute_probabilities.py --population zenodo --draws 5000 --workers 2
python scripts/selection_adjustment.py
python scripts/window_audit.py
python scripts/window_gap_full.py
python scripts/priority_24h.py
python scripts/temporal_secondary.py
python scripts/heterogeneity_final.py
python scripts/influence_private.py
python scripts/segmentation.py
python scripts/ceiling_24h.py
python scripts/duration.py
python scripts/rmst_burden_groups.py
python scripts/time_varying.py
python scripts/discrete_duration.py
python scripts/vilnius.py
python scripts/prediction_final.py points
python scripts/prediction_final.py refit --model M03_RegDiscreteLogit --draws 1000 --workers 2
python scripts/prediction_final.py refit --model M17_LogisticHazard --draws 1000 --workers 7
python scripts/matched_prediction_pairs.py --model M03_RegDiscreteLogit --draws 200 --workers 1
python scripts/matched_prediction_pairs.py --model M17_LogisticHazard --draws 200 --workers 2
python scripts/prediction_diagnostics.py
python scripts/figures_final.py
python scripts/additional_figures.py
python scripts/reports_final.py
python scripts/abstracts.py
python scripts/verify_integrity.py
python -m pytest -q tests/test_final_clinical.py
```

The 200-draw matched refits are exploratory internal validation for only 13 patients, and use a single five-fold patient-grouped split per bootstrap replicate; five repeated grouped splits are used for the fixed-prediction point and interval analysis. These refits are substantially more expensive than a single frozen external comparison. The primary six-hour predictive comparisons use 1,000 complete training and evaluation refits per model.

The prior checksum lists include one tracked report (`af_termination_four_cohort_extension/reports/RESEARCH_LIMITATIONS_AND_FAILURES.md`) already changed before this baseline and three nontracked generated `.pyc` caches that differ from prior bytecode hashes. The entire set of tracked locked experiment paths has no diff against `bfa51e5a`. All six immutable source-checksum entries and the preceding clinical revision's 67 artifact hashes were verified. See `results/prior_checksum_verification.csv`. The source records are preserved and inherited registries are not rewritten.
