"""Check held-out identities, patient folds and risk values in completed benchmark stages."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["cohort", "patient", "record", "run"]
OUTCOME = ["duration", "terminated"]
HORIZONS = [360, 900, 1800, 3600, 7200, 21600]
FIXED_HORIZON_MODELS = {
    "Logistic", "RidgeLogistic", "RandomForestClassifier", "XGBoostClassifier", "CatBoostClassifier",
}


def audit(root, stages):
    manifest = pd.read_parquet(root / "core" / "episode_manifest.parquet")
    folds = pd.read_csv(root / "core" / "patient_splits.csv", dtype={"split": str})
    assert not manifest.duplicated(KEY).any()
    assert not folds.duplicated(["protocol", "patient"]).any()
    rows = []
    for stage in stages:
        data = pd.read_parquet(root / stage / "held_out_predictions.parquet")
        assert not data.duplicated(KEY + ["protocol", "model", "spec", "population"]).any()
        data["split"] = data.split.astype(str)
        checked = data.merge(folds, on=["protocol", "cohort", "patient"],
                             suffixes=("", "_expected"), how="left", validate="many_to_one")
        assert len(checked) == len(data) and checked.split.eq(checked.split_expected).all()
        for (protocol, model, spec, population), group in data.groupby(
                ["protocol", "model", "spec", "population"]):
            expected = manifest if population == "all" else manifest[manifest.prior_available.eq(1)]
            left = group[KEY + OUTCOME].sort_values(KEY).reset_index(drop=True)
            right = expected[KEY + OUTCOME].sort_values(KEY).reset_index(drop=True)
            pd.testing.assert_frame_equal(left, right, check_dtype=False)
            risk = group[[f"risk_{t}" for t in HORIZONS]].to_numpy()
            assert np.isfinite(risk).all() and ((risk >= -1e-6) & (risk <= 1 + 1e-6)).all()
            if model not in FIXED_HORIZON_MODELS:
                assert (np.diff(risk, axis=1) >= -1e-6).all()
            rows.append(dict(stage=stage, protocol=protocol, model=model, spec=spec,
                             population=population, episodes=len(group), patients=group.patient.nunique(),
                             splits=group.split.nunique()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("stages", nargs="+")
    args = parser.parse_args()
    checks = audit(args.artifact, args.stages)
    checks.to_csv(args.artifact / "combined" / "prediction_audit.csv", index=False)
    print(f"Verified {len(checks)} model-feature-population evaluations.")


if __name__ == "__main__":
    main()
