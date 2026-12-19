import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ecg_selection import assemble, summaries


def fixture():
    identity = dict(cohort="ZENODO", patient_id="ZENODO:001", record="001", onset_sec=100.0)
    windows = pd.DataFrame([{**identity, "start_sec": 0, "end_sec": 60,
                             "status": "automatic_candidate", "termination_60min": False}])
    manifest = pd.DataFrame([{**identity, "is_strict_6h_manifest": True, "terminated": 0,
                              "remaining_sec": 120.0, "dur_sec": 480.0, "unk_frac_6h": 0.0,
                              "burden_full_6h": 0.2, "density_strict100_6h": 0.5}])
    meta = pd.DataFrame([{k: v for k, v in identity.items() if k != "onset_sec"} |
                         {"age": 60.0, "sex": "female", "bmi": np.nan}])
    meds = pd.DataFrame([{k: v for k, v in identity.items() if k != "onset_sec"} |
                         {"rhythm_listing_conservative": np.nan, "beta_blocker": 0}])
    return windows, manifest, meta, meds


def test_censored_episode_and_missing_listing_are_kept_distinct():
    data = assemble(*fixture())
    row = summaries(data).iloc[0]
    assert row.censored_before_60m == 1
    assert row.known_persistent_60m == 0
    assert row.rhythm_status_known_patients == 0
    assert row.bmi_known_patients == 0


def test_mismatched_outcome_is_rejected():
    windows, manifest, meta, meds = fixture()
    windows.loc[0, "termination_60min"] = True
    with pytest.raises(ValueError, match="Horizon event"):
        assemble(windows, manifest, meta, meds)


def test_aggregate_counts_cover_all_strict_episodes():
    path = Path(__file__).resolve().parents[1] / "results/early_ecg_selection.csv"
    data = pd.read_csv(path)
    assert data.episodes.sum() == 734
    assert (data.terminated_within_60m + data.known_persistent_60m
            + data.censored_before_60m).eq(data.episodes).all()
    assert data.loc[data.candidate_status == "passes", "episodes"].sum() == 148
