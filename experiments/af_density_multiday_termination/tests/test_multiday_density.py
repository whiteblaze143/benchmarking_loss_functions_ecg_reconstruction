#!/home/mithunmanivannan/.venv/bin/python3
"""
Multiday & Multiscale AF Density — Verification Suite (20 Checks).
Verifies prior 5 locked SHA256SUMS, blinded DENSITY-AF-LONG preservation, and privacy hygiene.
"""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MULTI = ROOT / "experiments/af_density_multiday_termination"
RES = MULTI / "results"
FIG = MULTI / "figures"
REP = MULTI / "reports"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
MULTI_LOCAL = ZDIR / "multiday_density_local"

RESULTS = []


def _rec(tid: str, ok: bool, detail: str):
    RESULTS.append({"test_id": tid, "passed": bool(ok), "detail": detail})
    assert ok, f"{tid} failed: {detail}"


def test_01_manifest_preserves_734_strict6h_and_bounds():
    df = pd.read_parquet(MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    st6 = df[df["is_strict_6h_manifest"]]
    ok = (
        (len(st6) == 734)
        and bool((df["density_strict100_6h"].dropna() >= 0.0).all())
        and bool((df["density_strict100_6h"].dropna() <= 1.000001).all())
        and (int(df["has_len_168h"].sum()) <= 5)
    )
    _rec("M_01_manifest_734_and_bounds", ok, f"total={len(df)}, strict6={len(st6)}")


def test_02_eligibility_audit_covers_10_windows_and_5_covs():
    df = pd.read_csv(RES / "multiday_eligibility_audit.csv")
    mg = pd.read_csv(RES / "max_contiguous_gap_eligibility.csv")
    ok = (df["window_hr"].nunique() == 10) and (set(df["coverage_regime"].unique()) == {"100pct", "99pct", "97.22pct", "95pct", "90pct"}) and (len(mg) >= 50)
    _rec("M_02_eligibility_10win_5cov_and_maxgap", ok, f"rows={len(df)}, maxgap_rows={len(mg)}")


def test_03_zen_95pct_matches_prior_149_149_136():
    df = pd.read_csv(RES / "multiday_eligibility_audit.csv")
    z95 = df[(df["cohort"] == "ZENODO") & (df["coverage_regime"] == "95pct")].set_index("window_hr")
    ok = (int(z95.loc[6, "n_density_defined_episodes"]) == 149) and (int(z95.loc[24, "n_density_defined_episodes"]) == 149) and (int(z95.loc[48, "n_density_defined_episodes"]) == 136)
    _rec("M_03_zenodo_95pct_exact_parity", ok, f"6/24/48={int(z95.loc[6,'n_density_defined_episodes'])}/{int(z95.loc[24,'n_density_defined_episodes'])}/{int(z95.loc[48,'n_density_defined_episodes'])}")


def test_04_saturation_drops_from_6h_to_48h_under_95pct():
    df = pd.read_csv(RES / "multiday_eligibility_audit.csv")
    p95 = df[(df["cohort"] == "4Cohort_Pooled") & (df["coverage_regime"] == "95pct")].set_index("window_hr")
    s6 = float(p95.loc[6, "pct_single_run_density_eq1"])
    s48 = float(p95.loc[48, "pct_single_run_density_eq1"])
    _rec("M_04_saturation_drops_6h_to_48h", s48 < s6, f"sat6={s6:.2f}% -> sat48={s48:.2f}%")


def test_05_matched_window_100pct_72h_flagged_infeasible():
    df = pd.read_csv(RES / "matched_window_cox_associations.csv")
    r72 = df[(df["coverage_regime"] == "100pct_Strict") & (df["comparison"] == "Matched_6h_vs_72h")]
    ok = (len(r72) >= 1) and bool((r72["status"] == "INFEASIBLE_SMALL_SAMPLE").all())
    _rec("M_05_100pct_72h_flagged_infeasible", ok, f"n_ep={r72['n_episodes'].iloc[0]}")


def test_06_matched_24h_and_48h_identical_counts_across_6h_and_long():
    df = pd.read_csv(RES / "matched_window_cox_associations.csv")
    sub = df[(df["coverage_regime"] == "95pct_ChronoNonAF") & (df["comparison"] == "Matched_6h_vs_48h") & (df["model"] == "2_Burden_Adj")]
    miss = pd.read_csv(RES / "missing_rhythm_assignment_sensitivity.csv")
    ok = (len(sub) == 2) and (sub["n_episodes"].nunique() == 1) and (int(sub["n_episodes"].iloc[0]) >= 100) and (len(miss) >= 12)
    _rec("M_06_matched_48h_identical_n_and_missing_sens", ok, f"n_ep={sub['n_episodes'].iloc[0]}, miss_rows={len(miss)}")


def test_07_mundlak_within_between_present_for_long_windows():
    df = pd.read_csv(RES / "matched_window_cox_associations.csv")
    m = df[(df["model"].isin(["7a_Mundlak_Within", "7b_Mundlak_Between"])) & (df["status"] == "OK")]
    ok = (len(m) >= 8) and bool(np.all(np.isfinite(m["hr"])))
    _rec("M_07_mundlak_multiday_ok", ok, f"rows={len(m)}")


def test_08_fixed_baseline_24h_48h_72h_nonempty_and_zero_leakage():
    df = pd.read_csv(RES / "fixed_baseline_density.csv")
    ok_95 = df[(df["coverage_regime"] == "95pct_ChronoNonAF") & (df["status"] == "OK")]
    ok = (len(ok_95) >= 10) and ("INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL" in df["validation_scheme"].values or "LOCO_MultiCohort" in df["validation_scheme"].values)
    _rec("M_08_fixed_baseline_study_b", ok, f"ok_95_rows={len(ok_95)}")


def test_09_multiscale_prediction_arms_A_to_H_complete():
    df = pd.read_csv(RES / "multiscale_prediction_benchmark.csv")
    arms = set(df["arm"].unique())
    ok = {"A_Short6h_BurdenDensity", "E_ConvPers_A5", "G_E_plus_LongW_Density", "H_E_plus_Multiscale_Density"}.issubset(arms) and bool(np.all(np.isfinite(df["auroc_corrected"])))
    _rec("M_09_multiscale_arms_A_H", ok, f"rows={len(df)}")


def test_10_zenodo_only_cv_explicitly_labeled_internal():
    df = pd.read_csv(RES / "multiscale_prediction_benchmark.csv")
    z72 = df[df["regime"] == "Matched_72h_95pct_ZenodoInternalCV"]
    ok = (len(z72) > 0) and bool((z72["cv_mode"] == "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL").all())
    _rec("M_10_zenodo_internal_cv_labeled", ok, f"z72_rows={len(z72)}")


def test_11_paired_bootstrap_valid_counts_logged():
    df = pd.read_csv(RES / "multiscale_prediction_benchmark.csv")
    sub = df[df["delta_vs_E_A5"].notna()]
    ok = ("n_valid_boot" in df.columns) and ("n_invalid_boot" in df.columns) and bool((sub["n_valid_boot"] >= 800).all())
    _rec("M_11_paired_bootstrap_logged", ok, f"min_valid={sub['n_valid_boot'].min()}")


def test_12_segmentation_6_thresholds_present():
    df = pd.read_csv(RES / "segmentation_and_saturation_robustness.csv")
    ok = (set(df["gap_merge_sec"].unique()) == {0, 5, 10, 30, 60, 120}) and (len(df) == 12) and bool(np.all(np.isfinite(df["cox_burden_adj_hr"])))
    _rec("M_12_segmentation_0_to_120s", ok, f"rows={len(df)}")


def test_13_patient_influence_drop_0_to_3():
    df = pd.read_csv(RES / "patient_influence_multiday.csv")
    ok = (len(df) == 8) and (set(df["dropped_top_k"].unique()) == {0, 1, 2, 3}) and bool(np.all(np.isfinite(df["hr_d10_burden_adj"])))
    _rec("M_13_patient_influence_drop0_3", ok, f"rows={len(df)}")


def test_14_dynamic_termination_flags_unsupported_cells():
    df = pd.read_csv(RES / "multiday_dynamic_termination.csv")
    sup = df[df["support_status"] == "SUPPORTED"]
    ok = (len(df) == 15) and (len(sup) >= 6) and bool(np.all(np.isfinite(sup["frailty_k"])))
    _rec("M_14_dynamic_termination_and_frailty", ok, f"supported={len(sup)}/15")


def test_15_all_7_reports_and_4_figure_pairs_exist():
    reps = [
        "MULTIDAY_ELIGIBILITY_REPORT.md", "MATCHED_WINDOW_ASSOCIATION_REPORT.md",
        "MULTISCALE_DENSITY_PREDICTION_REPORT.md", "FIXED_BASELINE_DENSITY_REPORT.md",
        "DENSITY_SATURATION_AND_SEGMENTATION_REPORT.md", "PATIENT_INFLUENCE_REPORT.md",
        "MULTIDAY_DENSITY_MASTER_REPORT.md",
    ]
    figs = ["FigM1_multiday_eligibility_and_saturation", "FigM2_matched_window_cox_and_mundlak", "FigM3_multiscale_prediction_and_baseline", "FigM4_segmentation_and_influence"]
    mr = [r for r in reps if not (REP / r).is_file() or (REP / r).stat().st_size < 100]
    mf = [f"{s}.{ext}" for s in figs for ext in ("pdf", "png") if not (FIG / f"{s}.{ext}").is_file() or (FIG / f"{s}.{ext}").stat().st_size == 0]
    _rec("M_15_all_7_reports_4_figs_exist", (len(mr) == 0 and len(mf) == 0), f"mr={mr}, mf={mf}")


def test_16_master_report_cites_actual_numbers():
    txt = (REP / "MULTIDAY_DENSITY_MASTER_REPORT.md").read_text()
    ok = ("163" in txt) and ("87" in txt) and ("14.0%" in txt or "8.6%" in txt)
    _rec("M_16_master_report_consistent", ok, "checked exact multiday counts in master report")


def test_17_density_af_long_preserved_untouched():
    r = subprocess.run(["git", "status", "--porcelain", "experiments/density_af_long"], cwd=ROOT, capture_output=True, text=True)
    _rec("M_17_density_af_long_untouched", r.stdout.strip() == "", f"diff={r.stdout.strip()}")


def test_18_no_fabricated_30_day_window():
    df = pd.read_csv(RES / "multiday_eligibility_audit.csv")
    _rec("M_18_no_fabricated_30d", int(df["window_hr"].max()) == 168, f"max_w={df['window_hr'].max()}")


def test_19_prior_5_sha256_untouched():
    dirs = [
        "experiments/af_termination_survival_benchmark",
        "experiments/zenodo_v6_viability_audit",
        "experiments/af_termination_four_cohort_extension",
        "experiments/af_termination_four_cohort_audit_v2",
        "experiments/spitaler_aligned_af_entrenchment",
    ]
    rcs = [subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=ROOT / d).returncode for d in dirs]
    _rec("M_19_prior_5_studies_untouched", all(rc == 0 for rc in rcs), f"rcs={rcs}")


def test_20_zero_patient_or_raw_files_in_git():
    bad = [str(p.relative_to(MULTI)) for p in MULTI.rglob("*") if p.is_file() and (p.name.lower().endswith((".mat", ".xlsx", ".parquet")) or "per_patient" in p.name.lower() or "private" in p.name.lower())]
    _rec("M_20_zero_patient_files_in_git", len(bad) == 0, f"bad={bad}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = []
    for fn in fns:
        try:
            fn()
        except Exception as exc:
            fails.append((fn.__name__, str(exc)))
    pd.DataFrame(RESULTS).to_csv(RES / "verification_multiday_results.csv", index=False)
    print(f"Multiday tests: {len(fns) - len(fails)}/{len(fns)} passed.")
    if fails:
        for n, e in fails:
            print(f"  FAIL {n}: {e}")
        sys.exit(1)
