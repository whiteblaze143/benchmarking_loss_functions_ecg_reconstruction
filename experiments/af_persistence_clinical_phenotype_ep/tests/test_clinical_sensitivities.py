import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fit_clinical_sensitivities as clinical


def test_clinical_reference_uses_adjustment_complete_cases(monkeypatch):
    fields = set(sum(clinical.ARMS.values(), [])) | set(clinical.CORE)
    data = pd.DataFrame({field: [0.1, 0.2, 0.3] for field in fields})
    data["patient_id"] = ["a", "b", "c"]
    data["E"] = [1, 1, 0]
    data["rhythm_listing"] = [1, np.nan, 0]
    fitted = []

    def fake_fit(frame, columns, penalty):
        fitted.append((tuple(frame.patient_id), columns, penalty))
        return {"status": "exploratory", "log_hr": len(frame) / 10}

    monkeypatch.setattr(clinical, "fit_density", fake_fit)
    rows = list(clinical.matched_fits(data, "rolling", 48, "synthetic"))
    adjusted = [row for row in rows if row["arm"] == "C7"]
    assert len(adjusted) == 2
    assert all(row["patients"] == 2 and row["matched_reference_log_hr"] == 0.2 for row in adjusted)
    assert (("a", "c"), clinical.CORE, 0.001) in fitted


def test_unavailable_covariate_does_not_fall_back_to_unadjusted_model(monkeypatch):
    fields = set(sum(clinical.ARMS.values(), [])) | set(clinical.CORE)
    data = pd.DataFrame({field: [0.1] for field in fields})
    data["patient_id"], data["E"], data["lvef"] = "a", 1, np.nan
    monkeypatch.setattr(clinical, "fit_density", lambda *args: {"status": "stub", "log_hr": 0.0})
    rows = list(clinical.matched_fits(data, "fixed", 48, "synthetic"))
    assert [row["status"] for row in rows if row["arm"] == "C5"] == ["covariates_unavailable"]
