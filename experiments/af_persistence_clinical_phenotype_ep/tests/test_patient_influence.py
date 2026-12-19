import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_patient_influence import arm_features, assign_folds


def test_burden_replacement_is_confined_to_one_arm():
    arms = arm_features("density_long", "burden_long")
    base = arms["locked_A5"]
    assert "w6h_burden" in base
    assert "w6h_burden" not in arms["A5_replace_short_burden"]
    assert arms["A5_plus_long_density"] == base + ["density_long"]
    assert arms["A5_plus_long_burden"] == base + ["burden_long"]
    assert arms["A5_plus_long_burden_density"] == base + ["burden_long", "density_long"]


def test_fold_membership_keeps_patient_episodes_together():
    data = pd.DataFrame({"patient_id": [i // 3 for i in range(30)],
                         "E": [0, 0, 1] * 10, "T": 30})
    data["fold"] = assign_folds(data)
    assert data.groupby("patient_id").fold.nunique().eq(1).all()
    assert data.fold.nunique() == 5
