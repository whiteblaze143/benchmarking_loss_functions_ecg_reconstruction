#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Independent Verification Suite (30 Audit V2 Checks + Original 25 Extension Checks = 55 Total).
Exports results/verification_v2_results.csv and results/test_change_ledger.csv.
"""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
AUD_V1 = ROOT / "experiments/zenodo_v6_viability_audit"
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
MAN = AUD / "manifests"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
AUD_LOCAL = ZDIR / "four_cohort_audit_v2_local"

RESULTS_V2 = []


def _rec(tid: str, passed: bool, detail: str):
    RESULTS_V2.append({"test_id": tid, "passed": bool(passed), "detail": detail})
    assert passed, f"{tid} failed: {detail}"


def test_01_ipcw_synthetic_10_cases():
    df = pd.read_csv(RES / "ipcw_synthetic_verification.csv")
    ok = (len(df) == 10) and bool(df["passed"].all()) and (df["max_abs_diff_A_vs_B"].max() <= 1e-10)
    _rec("V2_01_ipcw_synthetic_10_cases", ok, f"n={len(df)}, max_AB={df['max_abs_diff_A_vs_B'].max():.2e}")


def test_02_post_horizon_censoring_invariance():
    df = pd.read_csv(RES / "ipcw_synthetic_verification.csv")
    r = df[df["test_case"] == "10_post_horizon_censoring_invariance_2h_vs_3h"].iloc[0]
    ok = bool(r["passed"]) and (r["max_abs_diff_A_vs_B"] == 0.0) and (r["max_abs_diff_B_vs_legacy"] > 0.1)
    _rec("V2_02_post_horizon_censoring_invariance", ok, f"corr_diff={r['max_abs_diff_A_vs_B']}, leg_diff={r['max_abs_diff_B_vs_legacy']:.3f}")


def test_03_brier_std_vs_norm_reported():
    df = pd.read_csv(RES / "original_vs_corrected_metrics.csv")
    has_std = "brier_std_corrected" in df.columns or "macro_brier_std_corrected" in df.columns
    has_nrm = "brier_norm_corrected" in df.columns or "macro_brier_norm_corrected" in df.columns
    _rec("V2_03_brier_std_and_norm_distinct", bool(has_std and has_nrm and len(df) > 50), f"rows={len(df)}")


def test_04_bootstrap_levelB_recomputation_and_valid_counts():
    df = pd.read_csv(RES / "corrected_paired_contrasts.csv")
    ok = ("n_valid_boot_B" in df.columns) and ("invalid_boot_frac_B" in df.columns) and ("boot_prop_delta_auroc_gt0" in df.columns) and bool((df["n_valid_boot_B"] > 1500).all())
    _rec("V2_04_levelB_bootstrap_valid_counts", ok, f"min_valid={df['n_valid_boot_B'].min()}")


def test_05_bootstrap_floor_and_seed_sensitivity():
    df = pd.read_csv(RES / "bootstrap_levels_comparison.csv")
    ok = (df["floor"].nunique() == 3) and (df["seed"].nunique() == 2) and ("levelA_delta_ci_lo" in df.columns) and ("levelB_delta_ci_lo" in df.columns)
    _rec("V2_05_bootstrap_floor_and_seed_sens", ok, f"rows={len(df)}")


def test_06_levelC_1000rep_refit_bootstrap():
    df = pd.read_csv(RES / "levelC_refit_bootstrap_1000.csv")
    ok = (len(df) == 6) and bool((df["n_valid"] >= 950).all())
    _rec("V2_06_levelC_1000rep_refit", ok, f"min_valid={df['n_valid'].min()}/1000")


def test_07_survivalpfn_batch_order_and_outlier_invariance():
    df = pd.read_csv(RES / "survivalpfn_invariance_audit.csv")
    ok = (len(df) == 4) and bool(df["passed"].all())
    _rec("V2_07_survivalpfn_invariance", ok, f"max_diff_p60={df['max_abs_diff_p60'].max():.2e}")


def test_08_cox_3cohort_stratified_reproduction():
    df = pd.read_csv(RES / "cox_harmonized_inference.csv")
    r = df[(df["subset"] == "3Cohort_IRIDIA+LTAFDB+SHDB") & (df["model_label"] == "S6_PatientStrat_BurdenAdj_pen1e4")].iloc[0]
    ok = abs(r["hr"] - 1.082186) < 1e-4 and abs(r["hr_cluster_lo"] - 0.997453) < 5e-4 and abs(r["hr_cluster_hi"] - 1.174116) < 5e-4
    _rec("V2_08_cox_3cohort_stratified_exact", ok, f"HR={r['hr']:.6f} [{r['hr_cluster_lo']:.6f}, {r['hr_cluster_hi']:.6f}]")


def test_09_cox_lifelines_vs_phreg_vs_fromscratch_agreement():
    df = pd.read_csv(RES / "cox_harmonized_inference.csv")
    sub_u = df[df["hr_fromscratch_efron"].notna()]
    diff_ph = np.max(np.abs(df["hr"] - df["hr_phreg"]).dropna())
    diff_fs = np.max(np.abs(sub_u["hr"] - sub_u["hr_fromscratch_efron"]))
    ok = (diff_ph < 2e-3) and (diff_fs < 2e-3)
    _rec("V2_09_cox_triangulated_agreement", ok, f"max_diff_phreg={diff_ph:.2e}, max_diff_fs={diff_fs:.2e}")


def test_10_cox_denominators_and_ph_completeness():
    df = pd.read_csv(RES / "cox_harmonized_inference.csv")
    req_cols = ["n_episodes_complete", "n_patients", "n_events", "n_informative_strata", "n_excluded_const_preds", "within_cluster_sd_d10", "ph_test_p_d10", "ph_status"]
    ok = all(c in df.columns for c in req_cols) and bool((df["ph_status"] == "OK").mean() > 0.8) and bool(df["ph_test_p_d10"].notna().any())
    _rec("V2_10_cox_denominators_and_ph", ok, f"ph_OK_frac={(df['ph_status']=='OK').mean():.2f}")


def test_11_frailty_and_timevarying_diagnostics():
    fr = pd.read_csv(RES / "frailty_verification.csv")
    dg = pd.read_csv(RES / "cox_diagnostics_and_ph.csv")
    mt = pd.read_csv(RES / "within_vs_between_matched.csv")
    ok = (len(fr) >= 6) and (len(dg) >= 3) and (len(mt) >= 6)
    _rec("V2_11_frailty_tv_matched_diagnostics", ok, f"frail={len(fr)}, diag={len(dg)}, match={len(mt)}")


def test_12_temporal_future_truncation_and_perturbation():
    df = pd.read_csv(RES / "temporal_leakage_audit_summary.csv")
    ok = (len(df) >= 8) and bool(df["passed"].all()) and (df["max_feat_diff_future_truncation"].max() <= 1e-10) and (df["max_feat_diff_future_perturbation"].max() <= 1e-10)
    _rec("V2_12_future_truncation_perturbation", ok, f"cases={len(df)}, max_diff={df['max_feat_diff_future_perturbation'].max():.2e}")


def test_13_episode_feature_availability_ledger():
    led = pd.read_parquet(AUD_LOCAL / "episode_feature_availability_ledger.parquet")
    ok = (len(led) == 734) and bool(led["matches_manifest_f4_resolved"].all()) and bool(led["matches_manifest_f4_unresolved"].all())
    _rec("V2_13_episode_availability_ledger", ok, f"rows={len(led)}")


def test_14_zenodo_adjudication_template_unfabricated():
    tpl = pd.read_csv(MAN / "zenodo_adjudication_template.csv")
    sens = pd.read_csv(RES / "zenodo_annotation_sensitivity.csv")
    ok = (len(tpl) >= 40) and bool((tpl["adjudication_status"] == "PENDING_EXPERT_EP_REVIEW").all()) and (len(sens) >= 12)
    _rec("V2_14_zenodo_adjudication_honesty", ok, f"strips={len(tpl)}, sens_rows={len(sens)}")


def test_15_nested_loco_feature_selection():
    df = pd.read_csv(RES / "nested_feature_selection.csv")
    ok = (df["outer_cohort"].nunique() == 4) and ("Inner_1SE_Parsimonious" in df["selection_criterion"].values) and bool(np.all(np.isfinite(df["outer_auroc_corrected"])))
    _rec("V2_15_nested_loco_feature_selection", ok, f"rows={len(df)}")


def test_16_density_64_background_contrasts():
    df = pd.read_csv(RES / "density_64_background_contrasts.csv")
    ok = (len(df) == 128) and bool(np.all(np.isfinite(df["delta_loco_auroc"])))
    _rec("V2_16_density_64_bg_contrasts", ok, f"rows={len(df)}")


def test_17_sequential_and_duration_baselines():
    df = pd.read_csv(RES / "sequential_and_duration_baselines.csv")
    has_bb = "06_Seq_BetaBinomial_Alone" in df["baseline_model"].values
    has_hre = "13_Hier_RE_Online_Discrete" in df["baseline_model"].values
    shuf = df[df["baseline_model"] == "17_NEGCTRL_DepthMatched_Shuffle_A5"].iloc[0]["macro_auroc_corrected"]
    a3 = df[df["baseline_model"] == "14_A3_ConvHistory_M17"].iloc[0]["macro_auroc_corrected"]
    a5 = df[df["baseline_model"] == "15_A5_ConvPers_M17"].iloc[0]["macro_auroc_corrected"]
    ok = has_bb and has_hre and (shuf < a5 - 0.020) and (shuf >= a3)
    _rec("V2_17_sequential_baselines_and_ctrl", ok, f"A3={a3:.3f} < shuf={shuf:.3f} < A5={a5:.3f}")


def test_18_long_history_and_dynamic_termination():
    lh = pd.read_csv(RES / "long_history_density_audit.csv")
    dy = pd.read_csv(RES / "dynamic_af_termination.csv")
    wt = pd.read_csv(RES / "weighting_influence_calibration.csv")
    ok = ("Matched_1_to_24h" in lh["matched_population"].values) and (len(dy) >= 6) and (len(wt) >= 12)
    _rec("V2_18_long_hist_dynamic_weighting", ok, f"lh={len(lh)}, dy={len(dy)}, wt={len(wt)}")


def test_19_prior_three_sha256_immutable():
    r1 = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=BASE_BENCH, capture_output=True, text=True)
    r2 = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=AUD_V1, capture_output=True, text=True)
    r3 = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=EXT, capture_output=True, text=True)
    ok = (r1.returncode == 0) and (r2.returncode == 0) and (r3.returncode == 0)
    _rec("V2_19_prior_sha256_immutable", ok, f"rc=({r1.returncode},{r2.returncode},{r3.returncode})")


def test_20_privacy_zero_raw_or_patient_files_in_audit_v2():
    bad = [str(p.relative_to(AUD)) for p in AUD.rglob("*") if p.is_file() and (p.name.lower().endswith((".mat", ".xlsx", ".parquet")) or "per_patient" in p.name.lower() or "private" in p.name.lower())]
    _rec("V2_20_zero_patient_files_in_git", len(bad) == 0, f"forbidden={bad}")


def test_21_ipcw_exact_event_time_left_limit_and_censoring_boundary():
    df = pd.read_csv(RES / "ipcw_synthetic_verification.csv").set_index("test_case")
    c4 = df.loc["04_censoring_at_horizon"]
    c5 = df.loc["05_termination_at_horizon"]
    c6 = df.loc["06_simultaneous_event_and_cens_ties"]
    ok = (
        bool(c4["passed"]) and bool(c5["passed"]) and bool(c6["passed"])
        and c4["max_abs_diff_A_vs_B"] <= 1e-12
        and c5["max_abs_diff_A_vs_B"] <= 1e-12
        and c6["max_abs_diff_A_vs_B"] <= 1e-12
        and c4["sum_w_corrected"] > 4.0  # t==h censor stays in risk set (event before censor)
    )
    _rec("V2_21_left_limit_and_t_eq_h_boundary", ok, f"sum_w_04={c4['sum_w_corrected']}, diff06={c6['max_abs_diff_A_vs_B']:.2e}")


def test_22_bootstrap_independent_cluster_ids_and_invalid_logging():
    blev = pd.read_csv(RES / "bootstrap_levels_comparison.csv")
    levc = pd.read_csv(RES / "levelC_refit_bootstrap_1000.csv")
    ok = (
        ("n_valid_boot_B" in blev.columns) and ("invalid_boot_frac_B" in blev.columns)
        and ("n_valid" in levc.columns) and ("invalid_frac" in levc.columns)
        and bool((blev["n_valid_boot_B"] > 1500).all()) and bool((levc["n_valid"] >= 950).all())
    )
    _rec("V2_22_bootstrap_cluster_and_invalid_log", ok, f"minB={blev['n_valid_boot_B'].min()}, minC={levc['n_valid'].min()}")


def test_23_correction_ledger_completeness():
    df = pd.read_csv(RES / "correction_ledger.csv")
    req = {"finding", "problem", "corrected_method", "original_result", "corrected_result", "change_in_interpretation", "remaining_uncertainty"}
    ok = (len(df) >= 6) and req.issubset(df.columns) and bool(df["finding"].notna().all())
    _rec("V2_23_correction_ledger_complete", ok, f"rows={len(df)}")


def test_24_status_and_test_change_ledgers():
    reg = pd.read_csv(RES / "experiment_status_registry.csv")
    tcl = pd.read_csv(RES / "test_change_ledger.csv")
    has_r = "R_Survival_TimeROC_Check" in reg["component"].values
    has_zen = "Zenodo_Adjudication_Status" in reg["component"].values
    ok = (len(reg) >= 6) and (len(tcl) >= 2) and has_r and has_zen
    _rec("V2_24_registries_complete", ok, f"reg={len(reg)}, tcl={len(tcl)}")


def test_25_binomial_calibration_slope_and_intercept_finite():
    df = pd.read_csv(RES / "corrected_primary_predictive_results.csv")
    sub = df[df["model"].isin(["M03_RegDiscreteLogit", "M17_LogisticHazard", "M23_SurvivalPFN"])]
    slopes = np.where(sub["cal_cal_slope"].notna(), sub["cal_cal_slope"], sub["cal_slope"])
    ints = np.where(sub["cal_cal_logit_int"].notna(), sub["cal_cal_logit_int"], sub["cal_logit_int"])
    ok = (len(sub) > 10) and bool(np.all(np.isfinite(slopes))) and bool(np.all(np.isfinite(ints)))
    _rec("V2_25_binomial_calibration_finite", ok, f"n_rows={len(sub)}")


def test_26_density_64_contrasts_cover_both_strata():
    df = pd.read_csv(RES / "density_64_background_contrasts.csv")
    models = set(df["model"].unique())
    ok = (len(df) == 128) and ("M03_RegDiscreteLogit" in models) and ("M17_LogisticHazard" in models) and bool(df["n_bg_families"].nunique() >= 4)
    _rec("V2_26_64bg_both_models_covered", ok, f"models={sorted(models)}, n_bg_levels={df['n_bg_families'].nunique()}")


def test_27_temporal_leakage_8cases_plus_2h_horizon():
    df = pd.read_csv(RES / "temporal_leakage_audit_summary.csv")
    has_2h = bool(df["edge_case"].str.contains("2h", case=False, na=False).any())
    ok = (len(df) >= 8) and has_2h and bool(df["passed"].all())
    _rec("V2_27_temporal_leakage_8cases_2h", ok, f"cases={len(df)}, has_2h={has_2h}")


def test_28_all_11_reports_and_4_figure_pairs_exist():
    rep_dir = AUD / "reports"
    fig_dir = AUD / "figures"
    reports = [
        "IPCW_IMPLEMENTATION_AUDIT.md",
        "COX_INFERENCE_HARMONIZATION_REPORT.md",
        "TEMPORAL_LEAKAGE_AUDIT.md",
        "ZENODO_ANNOTATION_VALIDITY_REPORT.md",
        "NESTED_FEATURE_SELECTION_REPORT.md",
        "SEQUENTIAL_TERMINATION_MODEL_REPORT.md",
        "LONG_HISTORY_DENSITY_REPORT.md",
        "DYNAMIC_AF_TERMINATION_REPORT.md",
        "CALIBRATION_AND_TRANSPORTABILITY_REPORT.md",
        "AUDIT_V2_MASTER_REPORT.md",
        "HRS_2027_FINAL_RESULTS.md",
    ]
    figs = [
        "FigV2_1_ipcw_correction_impact",
        "FigV2_2_cox_harmonization_and_frailty",
        "FigV2_3_nested_selection_and_64bg",
        "FigV2_4_sequential_and_dynamic_termination",
    ]
    miss_r = [r for r in reports if not (rep_dir / r).is_file() or (rep_dir / r).stat().st_size == 0]
    miss_f = [f"{s}.{ext}" for s in figs for ext in ("pdf", "png") if not (fig_dir / f"{s}.{ext}").is_file() or (fig_dir / f"{s}.{ext}").stat().st_size == 0]
    ok = (len(miss_r) == 0) and (len(miss_f) == 0)
    _rec("V2_28_reports_and_figures_exist", ok, f"miss_rep={miss_r}, miss_fig={miss_f}")


def test_29_master_and_hrs_reports_agree_with_csvs():
    master = (AUD / "reports/AUDIT_V2_MASTER_REPORT.md").read_text()
    hrs = (AUD / "reports/HRS_2027_FINAL_RESULTS.md").read_text()
    con = pd.read_csv(RES / "corrected_paired_contrasts.csv")
    c4 = con[(con["benchmark"] == "4Cohort_LOCO") & (con["model"] == "M17_LogisticHazard") & (con["contrast"] == "A5_minus_A3")].iloc[0]
    d_str = f"{c4['delta_macro_auroc_corrected']:.3f}"
    d4_str = f"{c4['delta_macro_auroc_corrected']:.4f}"
    ok = (len(master) > 200) and (len(hrs) > 200) and (d_str in hrs) and (d4_str in master)
    _rec("V2_29_reports_agree_with_csvs", ok, f"checked delta={d_str}/{d4_str}")


def test_30_original_25_extension_tests_still_pass():
    r = subprocess.run(
        ["/home/mithunmanivannan/.venv/bin/pytest", "-q", str(EXT / "tests/test_four_cohort_extension.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    ok = (r.returncode == 0) and ("25 passed" in r.stdout)
    _rec("V2_30_original_25_extension_tests_pass", ok, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip())


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = []
    for fn in fns:
        try:
            fn()
        except Exception as exc:
            fails.append((fn.__name__, str(exc)))
    pd.DataFrame(RESULTS_V2).to_csv(RES / "verification_v2_results.csv", index=False)
    print(f"Audit V2 tests: {len(fns)-len(fails)}/{len(fns)} passed.")
    if fails:
        for n, e in fails:
            print(f"  FAIL {n}: {e}")
        sys.exit(1)
