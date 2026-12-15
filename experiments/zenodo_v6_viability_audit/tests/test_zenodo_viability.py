import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "experiments/zenodo_v6_viability_audit"
RES = AUDIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "viability_audit_local"


def test_physiological_code_mapping_polarity():
    df = pd.read_csv(RES / "physiological_code_verification_summary.csv").set_index("metric")
    assert float(df.loc["n_files_checked", "value"]) == 39.0
    assert float(df.loc["n_files_other_codes", "value"]) == 0.0
    assert float(df.loc["max_dqrs_rr_median_diff_s", "value"]) < 0.01
    assert float(df.loc["pooled_win_auroc_rr_rmssd", "value"]) > 0.80
    assert float(df.loc["pooled_win_auroc_drr_iqr_over_med", "value"]) > 0.85
    assert float(df.loc["frac_dual_patients_rmssd_1_gt_0", "value"]) >= 0.90


def test_timeline_reconciliation_and_gap_integrity():
    pt_cov = pd.read_csv(LOCAL_OUT / "per_patient_coverage_audit.csv", dtype={"subject_id": str})
    assert len(pt_cov) == 39
    for gap_s in [5, 10, 30]:
        iv = pd.read_parquet(LOCAL_OUT / f"rhythm_intervals_gap{gap_s}s.parquet")
        assert iv["patient"].nunique() == 39
        assert set(iv["rhythm"].unique()).issubset({"AF", "nonAF", "unknown"})
        # Verify per-patient interval duration sum matches nominal_hours * 3600
        dur_sums = iv.groupby("patient")["dur_sec"].sum().reindex(pt_cov["subject_id"]).values
        nom_secs = pt_cov["nominal_hours"].values * 3600.0
        assert np.allclose(dur_sums, nom_secs, atol=1e-2)
        # Verify adjacent intervals never share identical rhythm
        for _, g in iv.groupby("patient"):
            g_s = g.sort_values("start_sec")
            r = g_s["rhythm"].values
            if len(r) > 1:
                assert np.all(r[1:] != r[:-1])
            # Verify contiguous tiling without gaps or overlaps
            if len(g_s) > 1:
                assert np.allclose(g_s["start_sec"].values[1:], g_s["end_sec"].values[:-1], atol=1e-6)


def test_strict_sap_blinding_compliance():
    forbidden = ("future_burden", "outcome_burden", "beta", "r_future", "p_value", "corr_")
    for csv_path in RES.glob("*.csv"):
        df = pd.read_csv(csv_path)
        for col in df.columns:
            low = col.lower()
            assert not any(tok in low for tok in forbidden), f"Forbidden outcome column {col} in {csv_path.name}"


def test_privacy_hygiene_no_raw_or_patient_files_in_repo():
    for p in AUDIT.rglob("*"):
        if p.is_file():
            low = p.name.lower()
            assert not low.endswith(".mat"), f"Raw MAT file inside repo: {p}"
            assert not low.endswith(".xlsx"), f"Raw Excel file inside repo: {p}"
            assert "per_patient" not in low, f"Per-patient table inside repo: {p}"
            assert "subject_info" not in low, f"Subject metadata inside repo: {p}"
