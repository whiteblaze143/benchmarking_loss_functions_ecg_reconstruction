import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rebuild_af_segmentation import history_metrics, history_resolution, segment


def rhythm(rows):
    frame = pd.DataFrame(rows, columns=["start_sec", "end_sec", "rhythm"])
    frame["dur_sec"] = frame.end_sec - frame.start_sec
    return frame


@pytest.mark.parametrize("interruption", [8, 10])
def test_return_at_or_before_threshold_merges_without_changing_occupancy(interruption):
    frame = rhythm([(0, 10, "nonAF"), (10, 500, "AF"), (500, 500 + interruption, "nonAF"),
                    (500 + interruption, 900, "AF"), (900, 1000, "nonAF")])
    (period,) = segment(frame, 10)
    assert period.interruptions == (interruption,)
    assert period.calendar_duration == period.af_duration + interruption
    assert period.confirmation == 910
    _, features = history_metrics(frame, [period], 1000, 1000)
    assert features["occupancy"][0] == pytest.approx(period.af_duration / 1000)
    assert features["bridged"][0] == pytest.approx(period.calendar_duration / 1000)


@pytest.mark.parametrize("boundary", ["unknown", "end"])
def test_censoring_at_or_before_confirmation_does_not_create_termination(boundary):
    rows = [(0, 10, "nonAF"), (10, 500, "AF"), (500, 510, "nonAF")]
    if boundary == "unknown":
        rows += [(510, 520, "unknown"), (520, 800, "AF")]
    period = segment(rhythm(rows), 10)[0]
    assert len(period.runs) == 1
    assert period.confirmation is None
    assert period.observed_end == 510
    assert history_resolution(period, 600) is None


def test_confirmation_delays_prior_outcome_availability():
    frame = rhythm([(0, 10, "nonAF"), (10, 500, "AF"), (500, 530, "nonAF")])
    (period,) = segment(frame, 10)
    assert period.candidate == 500
    assert history_resolution(period, 509) is None
    assert history_resolution(period, 510) == 1


def test_future_recurrence_does_not_enter_current_history_or_occupancy():
    truncated = rhythm([(0, 10, "nonAF"), (10, 500, "AF"), (500, 505, "nonAF")])
    complete = rhythm([(0, 10, "nonAF"), (10, 500, "AF"), (500, 509, "nonAF"), (509, 700, "AF")])
    left, right = segment(truncated, 10), segment(complete, 10)
    assert history_resolution(left[0], 505) == history_resolution(right[0], 505) is None
    assert history_metrics(truncated, left, 505, 505) == history_metrics(complete, right, 505, 505)


def test_nontermination_only_resolves_at_observed_af_beyond_horizon():
    frame = rhythm([(0, 10, "nonAF"), (10, 3969, "AF"), (3969, 3979, "nonAF"),
                    (3979, 4200, "AF"), (4200, 4300, "nonAF")])
    (period,) = segment(frame, 10)
    assert history_resolution(period, 3970) is None
    assert history_resolution(period, 3979) == 0


def test_four_cohort_rebuild_preserves_measured_occupancy():
    import numpy as np

    out = Path(__file__).resolve().parents[1] / "results"
    periods = pd.read_csv(out / "af_segmentation_periods.csv")
    assert len(periods) == 28
    for _, cohort in periods.groupby("cohort"):
        np.testing.assert_allclose(cohort.measured_af_sec, cohort.measured_af_sec.iloc[0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(periods.merged_calendar_sec,
                               periods.measured_af_sec + periods.interruption_sec, atol=1e-5, rtol=0)
    fits = pd.read_csv(out / "af_segmentation_cox.csv")
    original = fits[fits.threshold_sec == 0]
    pd.testing.assert_frame_equal(
        original[original.representation == "occupancy"].drop(columns="representation").reset_index(drop=True),
        original[original.representation == "bridged"].drop(columns="representation").reset_index(drop=True),
    )
