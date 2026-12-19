import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_low_auroc import REGIME, weighted_metrics


def test_weighted_auroc_direction_and_constant_scores():
    time = np.array([1, 1, 4000, 4000])
    event = np.array([1, 1, 0, 0])
    assert weighted_metrics(time, event, np.array([0.9, 0.8, 0.2, 0.1]))[2] == pytest.approx(1)
    assert weighted_metrics(time, event, np.full(4, 0.5))[2] == pytest.approx(0.5)
    assert weighted_metrics(time, event, np.array([0.1, 0.2, 0.8, 0.9]))[2] == pytest.approx(0)


def test_replay_matches_frozen_scores_and_population_within_fold():
    root = Path(__file__).resolve().parents[1]
    summary = pd.read_csv(root / "results/low_auroc_aggregation.csv")
    frozen = pd.read_csv(root.parent / "af_density_multiday_termination/results/multiscale_prediction_benchmark.csv")
    frozen = frozen[frozen.regime == REGIME]
    paired = summary[summary.arm != "population"].merge(frozen, on=["model", "arm"], validate="one_to_one")
    assert len(paired) == 6
    np.testing.assert_allclose(paired.pooled_auroc, paired.auroc_corrected, atol=1e-12, rtol=0)
    population = summary[summary.arm == "population"].iloc[0]
    assert population.fold_macro_auroc == pytest.approx(0.5)
    assert population.fold_pair_weighted_auroc == pytest.approx(0.5)
