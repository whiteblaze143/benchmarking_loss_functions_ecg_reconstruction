import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_missing_rhythm as audit


def make_record(rows):
    data = pd.DataFrame(rows, columns=["start_sec", "end_sec", "rhythm"])
    data["dur_sec"] = data.end_sec - data.start_sec
    return data


def test_bridge_burden_and_density_use_the_same_completed_path(monkeypatch):
    monkeypatch.setattr(audit, "WINDOW", 1000)
    record = make_record([(0, 200, "nonAF"), (200, 400, "AF"), (400, 450, "unknown"),
                          (450, 600, "AF"), (600, 1000, "nonAF")])
    result, unknown, max_gap = audit.measures(record, 1000)
    assert (unknown, max_gap) == (50, 50)
    assert result["M1"][0] == pytest.approx(0.35)
    assert result["M2"][0] == pytest.approx(0.4)
    assert result["M3"] == pytest.approx(result["M2"])
    assert result["M6"][0] == pytest.approx(350 / 950)
    assert result["M6"][1] == result["M1"][1]


def test_future_af_cannot_bridge_gap_at_cutoff(monkeypatch):
    monkeypatch.setattr(audit, "WINDOW", 1000)
    record = make_record([(0, 400, "nonAF"), (400, 900, "AF"),
                          (900, 1000, "unknown"), (1000, 1100, "AF")])
    result, _, _ = audit.measures(record, 1000)
    assert result["M3"] == pytest.approx(result["M1"])


def test_unrecorded_interval_is_not_silently_counted_as_known(monkeypatch):
    monkeypatch.setattr(audit, "WINDOW", 1000)
    record = make_record([(0, 400, "nonAF"), (500, 1000, "AF")])
    with pytest.raises(ValueError, match="complete window"):
        audit.measures(record, 1000)
