# AF density across temporal scales

This is a retrospective extension of the HRS analyses. The analysis varies the history window before AF onset, the elapsed duration of the current episode, and the prediction horizon. The prespecified exploratory reference is a 6-hour history, a 6-minute landmark, and a 60-minute horizon.

Start with the [evidence matrix](reports/TEMPORAL_SCALE_MASTER_EVIDENCE_MATRIX.md), the [HRS interpretation](reports/HRS_2027_INTERPRETATION_UPDATE.md), and the [analysis plan](plans/TEMPORAL_SCALE_ANALYSIS_PLAN.md). Figures T1–T7 are in `figures/`, and aggregate tables are in `results/`. The Zenodo AF annotation is mapped as `0 = non-AF`, `1 = AF`.

Episode-level risk sets and bridged timelines are stored under `/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/`; they are not repository artifacts. Scripts read the previously frozen Holter inputs from the original repository and the Zenodo annotations from that private data directory. Running the scripts requires the project Python environment and the existing four-cohort helpers.

The main workflow is numbered in `scripts/`. It includes risk-set reconstruction, coverage and unknown-rhythm sensitivity, matched associations, prediction, within/between and patient influence checks, nested selection, direct model-refitting bootstrap, landmark and horizon analyses, and figure/report generation. `19_figures.py` and `25_write_evidence_reports.py` consume aggregate result tables; run them after the model scripts complete. The synthetic checks can be run with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/mithunmanivannan/.venv/bin/python -m pytest -q \
  experiments/af_density_temporal_scale/tests/test_temporal_scale.py
```

These analyses are exploratory. Marginal intervals do not correct for the many windows and model comparisons. Fixed-prediction bootstrap intervals condition on the trained models; the separately labeled model-refitting bootstrap includes retraining. Patient-grouped Zenodo-only validation is internal validation.
