import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_matched_baseline_rolling import KEY, common_targets, merge_dynamic


def test_common_population_keeps_only_episodes_observed_at_all_cutoffs():
    data = pd.DataFrame([dict(cohort="x", patient_id="p", record="r", onset_sec=onset,
                              baseline_hours=hours)
                         for onset, windows in [(100, [24, 48]), (200, [24, 48, 72])]
                         for hours in windows])
    target = common_targets(data)
    assert target.onset_sec.tolist() == [200, 200, 200]
    assert target.baseline_hours.tolist() == [24, 48, 72]


def test_dynamic_join_rejects_conflicting_targets():
    from fit_matched_baseline_rolling import DYNAMIC

    fixed = pd.DataFrame([dict(zip(KEY, ["a", "p", "r", 1]), remaining_sec=5, terminated=1,
                               f4_n_prior_term_60m=0, f4_n_prior_resolved_60m=0)])
    rolling = fixed.assign(burden_full_6h=0.3, remaining_sec=6)
    for name in DYNAMIC:
        if name not in rolling:
            rolling[name] = 0
    with pytest.raises(AssertionError):
        merge_dynamic(fixed, rolling)


def test_public_scores_match_declared_support():
    results = Path(__file__).resolve().parents[1] / "results"
    support = pd.read_csv(results / "matched_baseline_rolling_support.csv")
    scores = pd.read_csv(results / "matched_baseline_rolling_scores.csv")
    joined = scores.merge(support.rename(columns={"comparison": "comparison_population"}),
                          on=["comparison_population", "baseline_hours"], validate="many_to_one")
    assert len(joined) == len(scores)
    assert joined.episodes.eq(joined.eligible_episodes).all()
    assert joined.patients.eq(joined.eligible_patients).all()
    common = support[support.comparison == "common_after_72h"]
    assert set(common.baseline_hours) == {24, 48, 72}
    assert common.eligible_episodes.nunique() == common.eligible_patients.nunique() == 1


def test_cross_window_interval_rejects_misaligned_episodes():
    import numpy as np
    from fit_matched_baseline_rolling import compare_baseline_lengths

    ref = pd.DataFrame([dict(zip(KEY, ["a", "p", "r", 1]), remaining_sec=6, terminated=1)])
    comp = ref.assign(onset_sec=2)
    probability = {"B13": np.array([0.5]), "B14": np.array([0.5])}
    metrics = {"B13": (0.5, 0.25), "B14": (0.5, 0.25)}
    with pytest.raises(AssertionError):
        compare_baseline_lengths({"internal": {24: (ref, (probability, metrics)),
                                               72: (comp, (probability, metrics))}})
