import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_fixed_baseline import future_counts, history_at_cutoff


def run(onset, offset, before="nonAF", after="nonAF"):
    return dict(onset_sec=onset, offset_sec=offset, dur_sec=offset - onset,
                pre_rhythm=before, post_rhythm=after)


def test_ongoing_baseline_run_resolves_at_its_horizon():
    runs = [run(0, 5000), run(5000, 5700, after="unknown")]
    early = history_at_cutoff(runs, 3959)
    at_horizon = history_at_cutoff(runs, 3960)
    assert early["unresolved"] == 1
    assert at_horizon["resolved_nontermination"] == 1
    assert at_horizon["historical_resolved"] == 0
    assert at_horizon["ongoing"] == 1
    assert at_horizon["mean_duration_lower_bound_sec"] == 3960
    later = history_at_cutoff(runs, 6000)
    assert later["confirmed_completed"] == 1
    assert later["ended_at_unknown_or_boundary"] == 1
    assert later["mean_exact_duration_sec"] == 5000
    assert later["mean_duration_lower_bound_sec"] == 700


def test_future_landmark_can_qualify_with_less_than_ten_minutes_of_monitoring():
    cutoff = 1000
    runs = [run(1000, 1500), run(1010, 1500, after="BOUNDARY_END"), run(1020, 1380)]
    assert future_counts(runs, cutoff) == dict(known_onsets=2, landmarks=1, resolved=0,
                                              terminations_all_followup=0)


@pytest.mark.parametrize("post", ["nonAF", "unknown"])
def test_exact_horizon_confirmed_termination_counts_as_event(post):
    history = history_at_cutoff([run(0, 3960, after=post)], 3960)
    assert history["resolved_termination"] == int(post == "nonAF")
    assert history["resolved_nontermination"] == int(post == "unknown")


def test_fixed_baseline_eligibility_reproduces_frozen_study_b_denominators():
    experiment = Path(__file__).resolve().parents[1]
    frozen = pd.read_csv(
        experiment.parent / "af_density_multiday_termination/results/fixed_baseline_density.csv")
    replay = pd.read_csv(experiment / "results/fixed_baseline_eligibility.csv")
    replay = replay[(replay.cohort == "ALL") & (replay.post_baseline_rule == "followup_600")]
    assert len(replay) == 33
    for hours in (24, 48, 72):
        row = replay[(replay.baseline_hours == hours) & (replay.coverage == "95pct")].iloc[0]
        target = frozen[(frozen.baseline_hr == hours) & (frozen.model == "1_BaseDensity_Only")].iloc[0]
        assert (row.landmark_episodes, row.landmark_patients, row.terminations_all_followup) == (
            target.n_episodes, target.n_patients, target.n_events)
    assert replay[replay.coverage == "strict"].landmark_episodes.eq(0).all()
