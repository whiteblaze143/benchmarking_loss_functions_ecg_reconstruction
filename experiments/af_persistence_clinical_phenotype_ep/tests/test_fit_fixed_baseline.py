import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_fixed_baseline import ARMS, PAIRS, beta_binomial_prior, splits


def test_each_increment_adds_density_only():
    for comparison, reference in PAIRS.items():
        assert ARMS[comparison] == ARMS[reference] + ["base_density"]


def test_prior_is_invariant_to_repeated_target_episodes():
    training = pd.DataFrame(dict(patient_id=["a", "a", "b", "c"], record=[1, 2, 1, 1],
                                 base_resolved=[4, 6, 4, 4], base_terminated=[1, 4, 4, 0]))
    duplicates = pd.concat([training, *[training.iloc[:1]] * 10], ignore_index=True)
    np.testing.assert_allclose(beta_binomial_prior(training)[0], beta_binomial_prior(duplicates)[0])


def test_external_splits_hold_out_each_complete_cohort():
    data = pd.DataFrame(dict(cohort=["a", "a", "b", "c", "c"]))
    seen = []
    for train, test in splits(data, "LOCO"):
        assert data.iloc[test].cohort.nunique() == 1
        assert set(data.iloc[train].cohort).isdisjoint(data.iloc[test].cohort)
        seen.extend(test)
    assert sorted(seen) == list(range(len(data)))


def test_primary_contrasts_use_same_population_and_point_estimates():
    root = Path(__file__).resolve().parents[1] / "results"
    score = pd.read_csv(root / "fixed_baseline_prediction.csv")
    contrast = pd.read_csv(root / "fixed_baseline_contrasts.csv")
    assert set(score.arm) == set(ARMS)
    assert set(zip(contrast.comparison, contrast.reference)) == set(PAIRS.items())
    keys = ["baseline_hours", "validation", "episodes", "patients"]
    long = score.melt(id_vars=keys + ["arm"], value_vars=["auroc", "brier"],
                      var_name="metric", value_name="estimate")
    paired = contrast.merge(long.rename(columns={"arm": "comparison", "estimate": "augmented"}),
                            on=keys + ["comparison", "metric"], validate="many_to_one")
    paired = paired.merge(long.rename(columns={"arm": "reference", "estimate": "base"}),
                          on=keys + ["reference", "metric"], validate="many_to_one")
    assert len(paired) == len(contrast)
    np.testing.assert_allclose(paired.augmented - paired.base, paired.delta, atol=1e-12, rtol=0)
