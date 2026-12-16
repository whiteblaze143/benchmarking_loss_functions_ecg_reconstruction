import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from history_depth_negative_control import shuffle_outcomes


def test_shuffle_preserves_depth_cohort_and_current_outcomes():
    data = pd.DataFrame({
        "cohort": ["a", "a", "a", "b", "b"],
        "f4_n_prior_resolved_60m": [2, 2, 2, 2, 0],
        "f4_n_prior_term_60m": [0, 1, 2, 1, 0],
        "terminated": [0, 1, 0, 1, 0],
        "remaining_sec": [50, 60, 70, 80, 90],
    })
    shuffled = shuffle_outcomes(data, np.random.default_rng(4))
    pd.testing.assert_series_equal(shuffled.terminated, data.terminated)
    pd.testing.assert_series_equal(shuffled.remaining_sec, data.remaining_sec)
    for key, group in data.groupby(["cohort", "f4_n_prior_resolved_60m"]):
        matching = shuffled.loc[group.index]
        assert sorted(group.f4_n_prior_term_60m) == sorted(matching.f4_n_prior_term_60m)
    assert (shuffled.f4_n_prior_term_60m + shuffled.f4_n_prior_nonterm_60m
            == shuffled.f4_n_prior_resolved_60m).all()
