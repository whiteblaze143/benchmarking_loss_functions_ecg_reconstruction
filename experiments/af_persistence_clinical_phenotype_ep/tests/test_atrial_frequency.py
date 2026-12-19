import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from atrial_frequency import measure, tq_mask
from validate_atrial_frequency import mixture


@pytest.mark.parametrize("method", ["median_template", "adaptive_template"])
def test_clean_known_frequency_and_units(method):
    ecg, beats, truth = mixture(120, "clean")
    result = measure(ecg, 500, np.rint(beats * 500).astype(int), method)
    assert abs(result["dominant_hz"] - truth) < 0.25
    assert result["afr_fpm"] == pytest.approx(result["dominant_hz"] * 60)
    assert result["afcl_ms"] == pytest.approx(1000 / result["dominant_hz"])


def test_ventricular_reduced_mask_preserves_original_clock():
    mask = tq_mask(250, [50, 150], 100)
    assert len(mask) == 250
    assert not mask[50] and not mask[150]
    assert mask[38] and mask[88]


def test_window_local_estimate_is_invariant_to_future_samples():
    ecg, beats, _ = mixture(120, "clean")
    peaks = np.rint(beats * 500).astype(int)
    before = measure(ecg[:10000], 500, peaks[peaks < 10000], "median_template")
    ecg[10000:] = np.nan
    after = measure(ecg[:10000], 500, peaks[peaks < 10000], "median_template")
    assert before == after


def test_lomb_recovers_tone_with_irregular_ventricular_masks():
    fs = 500
    t = np.arange(30 * fs) / fs
    peaks = np.rint(np.cumsum(np.tile([0.74, 0.86, 0.96], 11)) * fs).astype(int)
    result = measure(np.sin(2 * np.pi * 6.25 * t), fs, peaks[peaks < len(t)], "tq_lomb")
    assert result["dominant_hz"] == pytest.approx(6.25, abs=0.0625)


def test_simulation_reports_all_rates_and_absent_controls():
    import pandas as pd
    from validate_atrial_frequency import METHODS, RATES, SCENARIOS

    results = Path(__file__).resolve().parents[1] / "results"
    audit = pd.read_csv(results / "atrial_frequency_simulation.csv")
    assert len(audit) == len(RATES) * len(METHODS) * len(SCENARIOS)
    assert audit.trials.eq(24).all()
    absent = audit[audit.scenario.str.startswith("absent")]
    assert absent.mean_abs_error_hz.isna().all()
    assert absent.groupby("method").trials.sum().eq(360).all()
    assert (audit.accepted + audit.failed <= audit.trials).all()
