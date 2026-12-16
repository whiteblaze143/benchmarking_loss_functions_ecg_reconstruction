import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from history_depth_comparison import ARMS, count_prior_eligible


def run(onset, offset, before="nonAF"):
    return {"onset_sec": onset, "offset_sec": offset, "pre_rhythm": before}


def test_prior_count_uses_observed_six_minute_duration_and_excludes_target():
    runs = [run(0, 1000), run(500, 700), run(700, 5000), run(900, 1500, "unknown")]
    assert count_prior_eligible(runs, onset=700) == 1
    assert count_prior_eligible(runs, onset=800) == 2
    assert count_prior_eligible([run(0, 5000)], onset=1) == 1
    assert count_prior_eligible([run(0, 5000)], onset=0) == 0


def test_only_t4_adds_prior_outcomes_to_resolved_count():
    assert ARMS["T4_prior_outcomes"][:len(ARMS["T3_resolved_count"])] == ARMS["T3_resolved_count"]
    assert ARMS["T4_prior_outcomes"][-2:] == ["f4_n_prior_term_60m", "eb_prior_prob_60m"]


def test_invalid_short_run_cannot_become_eligible():
    assert count_prior_eligible([run(0, 360)], onset=500) == 0
    assert count_prior_eligible([run(0, 361)], onset=500) == 1


def test_contrasts_are_paired_and_t0_reproduces_parent():
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    scores = pd.read_csv(root / "results/history_depth_prediction.csv")
    contrasts = pd.read_csv(root / "results/history_depth_contrasts.csv")
    original = pd.read_csv(root.parent / "af_density_multiday_termination/results/multiscale_prediction_benchmark.csv")
    original = original[(original.regime == "4Cohort_Strict6h_LOCO_MultiscaleAvail")
                        & (original.arm == "D_ConvHistory_A3")].set_index("model")
    t0 = scores[(scores.validation == "LOCO") & (scores.arm == "T0_conventional")].set_index("model")
    np.testing.assert_allclose(t0.auroc, original.loc[t0.index, "auroc_corrected"], atol=1e-12, rtol=0)
    assert scores.episodes.eq(734).all() and scores.patients.eq(217).all()
    assert len(contrasts) == 8
    assert (contrasts.valid + contrasts.invalid == 2200).all()
