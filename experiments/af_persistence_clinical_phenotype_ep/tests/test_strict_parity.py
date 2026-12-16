import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_strict_parity import FIELDS, compare


def test_keyed_parity_detects_corruption_and_duplicate():
    key = dict(cohort="synthetic", patient_id="p", record="r", onset_sec=100.123456)
    current = pd.DataFrame([{**key, **dict.fromkeys(FIELDS, 0.0)}])
    locked = current.rename(columns=FIELDS)
    assert compare(current, locked)["numeric_disagreements"].sum() == 0
    current.loc[0, "density_strict100_6h"] = 0.15
    out = compare(current, locked).set_index("current_field")
    assert out.loc["density_strict100_6h", "numeric_disagreements"] == 1
    with pytest.raises(ValueError, match="unique"):
        compare(pd.concat([current, current]), locked)


def test_locked_history_resolves_before_landmark_and_ignores_future():
    from audit_prior_history import replay_locked

    frame = pd.DataFrame({
        "cohort": ["x"] * 4, "patient_id": ["p"] * 4, "record": ["r"] * 4,
        "onset_sec": [0, 5000, 7000, 10000],
        "offset_sec": [4200, 5500, 7500, 11000],
        "event_60m": [False, True, False, True],
        "censored_before_60m": [False, False, True, False],
    })
    expected = replay_locked(frame)
    assert expected[3].tolist() == [1, 1, 2]
    perturbed = frame.copy()
    perturbed.loc[3, "offset_sec"] = 50000
    assert replay_locked(perturbed).tolist() == expected.tolist()
    assert replay_locked(frame.iloc[:3]).tolist() == expected[:3].tolist()
