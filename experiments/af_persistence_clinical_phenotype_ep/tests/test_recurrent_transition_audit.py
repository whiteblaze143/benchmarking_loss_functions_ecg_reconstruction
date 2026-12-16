import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recurrent_transition_audit import intervals


def test_unknown_and_record_boundaries_censor_observed_states():
    frame = pd.DataFrame([
        (0, 5, "nonAF"), (5, 12, "AF"), (12, 15, "unknown"),
        (15, 20, "AF"), (20, 24, "nonAF"),
    ], columns=["start_sec", "end_sec", "rhythm"])
    result = list(intervals(frame))
    assert [(r["state"], r["known_entry"], r["event"]) for r in result] == [
        ("nonAF", False, True), ("AF", True, False),
        ("AF", False, True), ("nonAF", True, False),
    ]


def test_unobserved_gap_does_not_create_a_transition():
    frame = pd.DataFrame([(0, 5, "AF"), (6, 10, "nonAF")],
                         columns=["start_sec", "end_sec", "rhythm"])
    result = list(intervals(frame))
    assert not result[0]["event"]
    assert not result[1]["known_entry"]
