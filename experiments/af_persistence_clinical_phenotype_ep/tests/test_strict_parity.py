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
