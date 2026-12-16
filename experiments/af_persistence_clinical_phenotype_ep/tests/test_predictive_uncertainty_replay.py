from pathlib import Path

import numpy as np
import pandas as pd


def test_replay_covers_every_frozen_contrast():
    experiment = Path(__file__).resolve().parents[1]
    frozen = pd.read_csv(experiment.parent /
                         "af_density_multiday_termination/results/multiscale_prediction_benchmark.csv")
    frozen = frozen[frozen.delta_vs_E_A5.notna()].rename(columns={"arm": "comparison_arm"})
    replay = pd.read_csv(experiment / "results/predictive_uncertainty_replay.csv")
    matched = frozen.merge(replay, on=["regime", "model", "comparison_arm"],
                           validate="one_to_one", how="outer", indicator=True)
    assert matched["_merge"].eq("both").all()
    np.testing.assert_allclose(matched.delta, matched.delta_vs_E_A5, atol=1e-12, rtol=0)
    np.testing.assert_allclose(matched.estimate_comparison - matched.estimate_reference,
                               matched.delta, atol=1e-12, rtol=0)
    assert (matched.valid_replicates + matched.invalid_replicates == 2200).all()
    assert matched.loc[matched.cv_mode == "LOCO", "aggregation"].eq("cohort_macro").all()
    assert matched.loc[matched.cv_mode != "LOCO", "aggregation"].eq("episode_pooled").all()
