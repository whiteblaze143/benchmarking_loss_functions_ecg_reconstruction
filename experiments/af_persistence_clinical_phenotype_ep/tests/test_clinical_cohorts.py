import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_clinical_cohorts import compare_dates


def test_dates_preserve_same_day_and_missing_as_separate_categories():
    event = pd.Series(["2020-01-01", "2020-01-02", "2020-01-03", None, "2020-01-01"])
    anchor = pd.Series(["2020-01-02"] * 4 + [None])
    assert compare_dates(event, anchor) == dict(before=1, same_day=1, after=1, unknown=2)


def test_source_cascade_keeps_unavailable_metadata_missing():
    out = Path(__file__).resolve().parents[1] / "results"
    cascade = pd.read_csv(out / "clinical_eligibility_cascade.csv")
    unavailable = cascade[cascade.cohort == "LTAFDB"]
    assert unavailable.age_available.eq(0).all()
    assert unavailable.mean_age.isna().all()
    zenodo = cascade[(cascade.cohort == "ZENODO") & (cascade.stage == "rolling_48h_density")]
    assert zenodo.patients.tolist() == [16]
    assert zenodo.age_available.tolist() == [16]
