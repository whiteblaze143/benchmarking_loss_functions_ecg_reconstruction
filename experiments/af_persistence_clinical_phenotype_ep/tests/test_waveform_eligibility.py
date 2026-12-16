import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_waveform_eligibility import Waveform, quality_status, read_window


def test_half_open_waveform_window_ignores_future_perturbations(tmp_path):
    path = tmp_path / "ecg.mat"
    with h5py.File(path, "w") as handle:
        handle["ECG"] = np.arange(100, dtype=float)[:, None]
    wave = Waveform("ZENODO", "synthetic", 10, 1, "ECG", "uV", 100, (path,), True, True, True, True, "MAT")
    result, before = read_window(wave, 0.21, 4)
    assert result == "loaded"
    np.testing.assert_array_equal(before[:, 0], np.arange(3, 40))
    with h5py.File(path, "r+") as handle:
        handle["ECG"][40:] = np.nan
    _, after = read_window(wave, 0.21, 4)
    np.testing.assert_array_equal(before, after)
    assert quality_status(after) == "finite_nonflat"


def test_iridia_windows_reject_calibration_and_daily_breaks(tmp_path):
    path = tmp_path / "iridia.h5"
    with h5py.File(path, "w") as handle:
        handle["ecg"] = np.arange(200).reshape(100, 2)
    item = Waveform("IRIDIA", "rec", 10, 2, "I|II", "source", 200,
                    ((path, 0, 100, (0, 10)), (path, 100, 200, (0, 10))),
                    True, True, True, True, "source")
    assert read_window(item, 0, 1) == ("device_calibration", None)
    assert read_window(item, 9, 11) == ("daily_boundary", None)
    assert read_window(item, 11, 12)[1].shape == (10, 2)
    assert read_window(item, 19, 21) == ("outside_waveform", None)


def test_inventory_reports_released_shdb_rate_and_complete_landmark_windows():
    import pandas as pd

    results = Path(__file__).resolve().parents[1] / "results"
    source = pd.read_csv(results / "source_ecg_inventory.csv")
    shdb = source[source.cohort == "SHDB"].iloc[0]
    assert (shdb.released_sampling_hz, shdb.records, shdb.rhythm_sources) == (200, 128, 98)
    windows = pd.read_csv(results / "landmark_ecg_window_support.csv")
    assert windows.groupby(["start_sec", "end_sec"]).episodes.sum().eq(734).all()
    assert set(windows.status) == {"finite_nonflat"}
