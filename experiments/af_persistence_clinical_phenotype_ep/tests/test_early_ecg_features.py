import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_early_ecg_features as features
from audit_waveform_eligibility import Waveform
from validate_atrial_frequency import mixture


def test_qrs_concordance_is_one_to_one():
    f1, timing = features.concordance([100, 200], [98, 102, 205], 100)
    assert f1 == pytest.approx(0.8)
    assert timing == pytest.approx(0.035)


def test_source_qrs_are_cropped_and_detector_receives_millivolts(monkeypatch):
    signal, beats, _ = mixture(120, "clean")
    start, fs = 60, 500
    peaks = np.rint(beats * fs).astype(int)
    external = np.r_[100, start * fs + peaks, (start + 30) * fs]

    def detect(mv, rate):
        assert rate == fs
        np.testing.assert_allclose(mv, signal)
        return peaks

    monkeypatch.setattr(features, "detect", detect)
    item = Waveform("ZENODO", "synthetic", fs, 1, "ECG", "uV", 90000, (),
                    True, True, True, True, "MAT")
    measured = features.analyze_window(item, start, signal[:, None] * 1000, external)
    assert measured["qrs_agreement"] == 1
    assert measured["primary_beats"] == len(peaks)
    assert measured["median_candidate_hz"] == pytest.approx(8.125)


def test_no_temporal_matching_support_yields_no_frequency(monkeypatch):
    signal, beats, _ = mixture(120, "clean")
    fs = 500
    peaks = np.rint(beats * fs).astype(int)
    monkeypatch.setattr(features, "detect", lambda *args: peaks + 100)
    item = Waveform("SHDB", "synthetic", fs, 1, "ECG", "mV", len(signal), (),
                    True, True, True, True, "WFDB")
    output = features.analyze_window(item, 0, signal[:, None], peaks)
    assert output["status"] == "qrs_disagreement"
    assert "median_candidate_hz" not in output


def test_trajectory_requires_early_and_late_windows():
    import pandas as pd
    from summarize_early_ecg_trajectories import trajectories

    rows = pd.DataFrame(dict(cohort="synthetic", patient_id="a", record="a", onset_sec=0,
                             start_sec=[0, 60, 120, 240], end_sec=[60, 120, 180, 300],
                             status="automatic_candidate", termination_60min=False,
                             median_candidate_hz=[5.0, 5.1, 5.2, 5.4]))
    assert trajectories(rows).afr_slope_fpm_per_min.iloc[0] == pytest.approx(6)
    rows.loc[3, "status"] = "qrs_disagreement"
    assert not trajectories(rows).trajectory_slope_available.iloc[0]


def test_summary_suppresses_metric_with_fewer_than_five_contributors():
    import pandas as pd
    from audit_early_ecg_features import summarize
    rows = pd.DataFrame({
        'cohort': ['X'] * 6, 'start_sec': [0] * 6, 'end_sec': [60] * 6,
        'status': ['automatic_candidate'] * 6, 'patient_id': list('abcdef'),
        'termination_60min': [False] * 6, 'qrs_agreement': [1.] * 6,
        'qrs_timing_median_sec': [.01] * 6, 'ventricular_rate_bpm': [80.] * 6,
        'template_difference_hz': [.1, .1, .1, .1, None, None],
        'cross_channel_difference_hz': [None] * 6,
    })
    result = summarize(rows).iloc[0]
    assert result.patients == 6
    assert result.median_template_difference_hz_patients == 4
    assert pd.isna(result.median_template_difference_hz)
    assert result.median_qrs_agreement == 1.
