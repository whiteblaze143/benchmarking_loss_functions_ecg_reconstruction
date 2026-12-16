# Correction ledger

| Historical result | Historical implementation and problem | Replacement and verification | Interpretation and remaining work |
| --- | --- | --- | --- |
| Fixed-baseline AUROC up to approximately 0.789, labeled LOCO for selected rows | Patient-grouped internal folds generated predictions while cohort support assigned the label | Reproducible aggregate relabeling in scripts/relabel_parent_baseline.py. Verify every original numerical field against the parent table and compare the label to the fit loop. | Internal validation. Genuine held-out fitting and density-free paired contrasts remain pending. |
