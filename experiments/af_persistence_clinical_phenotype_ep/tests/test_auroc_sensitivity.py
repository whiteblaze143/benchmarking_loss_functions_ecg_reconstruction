from pathlib import Path

import numpy as np
import pandas as pd


def test_original_regularization_replays_frozen_patient_grouped_scores():
    root = Path(__file__).resolve().parents[1]
    sensitivity = pd.read_csv(root / "results/low_auroc_sensitivity.csv")
    baseline = sensitivity[(sensitivity.dropped_top_patients == 0)
                           & (sensitivity.inverse_regularization_C == 10)]
    frozen = pd.read_csv(root / "results/low_auroc_aggregation.csv")
    paired = baseline.merge(frozen, on=["model", "arm"], validate="one_to_one", suffixes=("_new", "_old"))
    assert len(paired) == 2
    np.testing.assert_allclose(paired.pooled_auroc_new, paired.pooled_auroc_old, atol=1e-12, rtol=0)
    assert sensitivity.groupby(["dropped_top_patients", "inverse_regularization_C"]).size().eq(2).all()
