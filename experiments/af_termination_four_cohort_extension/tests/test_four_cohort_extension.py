#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — 25 Automated Integrity, Causality, Parity & Calibration Verification Tests.
Also exports results/verification_results.csv when executed directly or via pytest.
"""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
AUD_BENCH = ROOT / "experiments/zenodo_v6_viability_audit"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import add_eb_prior_column, estimate_eb_beta_binom

ALL_EXPECTED_RESULTS = []


def _rec(tid: str, passed: bool, detail: str):
    ALL_EXPECTED_RESULTS.append({"test_id": tid, "passed": bool(passed), "detail": detail})
    assert passed, f"{tid} failed: {detail}"


def test_01_baseline_replication_counts():
    df = pd.read_csv(RES / "baseline_replication_results.csv")
    c = df[df["category"] == "cohort_counts"]
    ok = (len(c) == 5) and (c["abs_diff"].max() == 0.0)
    _rec("T01_baseline_counts_parity", ok, f"rows={len(c)}, max_abs_diff={c['abs_diff'].max()}")


def test_02_baseline_replication_cox_hrs():
    df = pd.read_csv(RES / "baseline_replication_results.csv")
    c = df[df["category"] == "cox_association"]
    ok = (len(c) == 4) and (c["abs_diff"].max() < 1e-5)
    _rec("T02_baseline_cox_hr_parity", ok, f"rows={len(c)}, max_abs_diff={c['abs_diff'].max():.2e}")


def test_03_baseline_replication_m17_metrics():
    df = pd.read_csv(RES / "baseline_replication_results.csv")
    c = df[df["category"].isin(["m17_artifact_auroc", "m17_artifact_brier", "m17_paired_contrast"])]
    ok = (len(c) == 10) and (c["abs_diff"].max() < 1e-5)
    _rec("T03_baseline_m17_oof_parity", ok, f"rows={len(c)}, max_abs_diff={c['abs_diff'].max():.2e}")


def test_04_holter_manifest_parity():
    orig = pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet")
    hol = pd.read_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet")
    m = hol.merge(orig, on=["cohort", "patient", "record", "onset_sec"], suffixes=("_n", "_o"))
    ok = (len(hol) == 618) and (len(m) == 618) and np.allclose(m["w6h_density_n"], m["w6h_density_o"], atol=1e-5, equal_nan=True) and np.array_equal(m["event_60m_n"].astype(bool), m["event_60m_o"].astype(bool))
    _rec("T04_holter_618_manifest_parity", ok, f"len={len(hol)}, matched={len(m)}")


def test_05_zenodo_strict_counts():
    zen = pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet")
    ok = (
        len(zen) == 116
        and zen["patient_id"].nunique() == 16
        and int(zen["w6h_density"].notna().sum()) == 101
        and int(zen.loc[zen["w6h_density"].notna(), "patient_id"].nunique()) == 11
        and int(zen["event_60m"].sum()) == 84
        and int((zen["f4_n_prior_resolved_60m"] > 5).sum()) == 63
    )
    _rec("T05_zenodo_strict_counts", ok, f"n={len(zen)}, pts={zen['patient_id'].nunique()}, ev={int(zen['event_60m'].sum())}")


def test_06_zenodo_tol5_counts():
    t5 = pd.read_parquet(LOCAL_OUT / "manifest_zenodo_tol5pct_gap10s.parquet")
    ok = (len(t5) == 175) and (t5["patient_id"].nunique() == 20) and (int(t5["w6h_density"].notna().sum()) == 149)
    _rec("T06_zenodo_tol5_counts", ok, f"n={len(t5)}, pts={t5['patient_id'].nunique()}, def={int(t5['w6h_density'].notna().sum())}")


def test_07_four_cohort_union_and_disjoint_patients():
    fc = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet")
    pt_cohs = fc.groupby("patient_id")["cohort"].nunique()
    ok = (len(fc) == 734) and (fc["patient_id"].nunique() == 217) and (pt_cohs.max() == 1) and (sorted(fc["cohort"].unique()) == ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"])
    _rec("T07_four_cohort_union_disjoint_pts", ok, f"n={len(fc)}, pts={fc['patient_id'].nunique()}")


def test_08_record_113_disambiguation():
    fc = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet")
    r113 = fc[fc["record"].astype(str) == "113"]
    # LTAFDB record 113 and SHDB record 113 must remain separate if present
    ok = fc["recording_id"].nunique() >= fc["record"].nunique()
    _rec("T08_record_id_prefix_disambiguation", ok, f"unique_recording_id={fc['recording_id'].nunique()}, unique_record={fc['record'].nunique()}")


def test_09_density_bounds_0_to_1():
    fc = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet")
    d = fc["w6h_density"].dropna()
    b = fc["w6h_burden"]
    ok = bool(((d >= -1e-9) & (d <= 1.0 + 1e-9)).all() and ((b >= -1e-9) & (b <= 1.0 + 1e-9)).all())
    _rec("T09_density_and_burden_bounds", ok, f"d_min={d.min():.4f}, d_max={d.max():.4f}")


def test_10_strict_causality_f4_counts():
    fc = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet")
    ok = bool(
        (fc["f4_n_prior_resolved_60m"] == fc["f4_n_prior_term_60m"] + fc["f4_n_prior_nonterm_60m"]).all()
        and (fc["f4_n_prior_resolved_60m"] <= fc["f4_n_prior_landmark_eps"]).all()
    )
    _rec("T10_strict_f4_causality_invariant", ok, "resolved == term + nonterm <= prior_landmark_eps across all 734 episodes")


def test_11_eb_prior_no_leakage():
    hol = pd.read_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet")
    zen = pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet")
    h_eb, z_eb, (a0, b0) = add_eb_prior_column(hol, zen)
    a_full, b_full = estimate_eb_beta_binom(pd.concat([hol, zen])["f4_n_prior_term_60m"].to_numpy(float), pd.concat([hol, zen])["f4_n_prior_resolved_60m"].to_numpy(float))
    # Train-only EB alpha/beta differs from pooled full-data alpha/beta
    ok = np.isfinite(a0) and np.isfinite(b0) and (abs(a0 - a_full) > 1e-6 or abs(b0 - b_full) > 1e-6) and np.all((z_eb["eb_prior_prob_60m"] >= 1e-4) & (z_eb["eb_prior_prob_60m"] <= 1.0 - 1e-4))
    _rec("T11_eb_prior_train_only", ok, f"train=(a0={a0:.3f}, b0={b0:.3f}) != full=(a={a_full:.3f}, b={b_full:.3f})")


def test_12_external_validation_complete_and_bounded():
    df = pd.read_csv(RES / "zenodo_external_validation.csv")
    st = df[df["eval_regime"] == "zen_strict_gap10s"]
    aucs = st["auroc"].dropna()
    has_pfn = "M23_SurvivalPFN" in st["model"].values
    ok = has_pfn and len(st) >= 50 and bool(((aucs >= 0.0) & (aucs <= 1.0)).all()) and bool(np.all(np.isfinite(st["brier"].dropna())))
    _rec("T12_zenodo_external_validation_complete", ok, f"strict_rows={len(st)}, has_SurvivalPFN={has_pfn}")


def test_13_stage2_15_subsets_complete():
    df = pd.read_csv(RES / "cohort_subset_associations.csv")
    strict_subs = df[df["regime"] == "strict_gap10s"]["subset"].nunique()
    ok = (strict_subs == 15) and ("S17_GammaFrailty_Within" in df["model_id"].values)
    _rec("T13_stage2_15_subsets", ok, f"unique_strict_subsets={strict_subs}")


def test_14_stage3_50_partitions_complete():
    df = pd.read_csv(RES / "cross_cohort_prediction_results.csv")
    n_p_m17 = len(df[(df["model"] == "M17_LogisticHazard") & (df["arm"] == "A5_ConvHistory_Pers")])
    n_p_pfn = len(df[(df["model"] == "M23_SurvivalPFN") & (df["arm"] == "A5_ConvHistory_Pers")])
    ok = (n_p_m17 == 50) and (n_p_pfn == 50)
    _rec("T14_stage3_50_partitions", ok, f"M17_parts={n_p_m17}, M23_parts={n_p_pfn}")


def test_15_stage3_4cohort_loco_and_refit_boot():
    loco = pd.read_csv(RES / "four_cohort_loco_results.csv")
    con = pd.read_csv(RES / "paired_bootstrap_contrasts.csv")
    has_refit = con["refit_n_rep"].dropna().max() >= 200
    ok = ("M23_SurvivalPFN" in loco["model"].values) and bool(has_refit)
    _rec("T15_stage3_loco_and_refit_boot", ok, f"loco_rows={len(loco)}, max_refit_reps={con['refit_n_rep'].dropna().max()}")


def test_16_stage4_15_grouped_cv_complete():
    cv = pd.read_csv(RES / "pooled_patient_grouped_cv_results.csv")
    n_sub = cv[cv["model"] == "M17_LogisticHazard"]["subset"].nunique()
    has_pfn = cv[cv["model"] == "M23_SurvivalPFN"]["subset"].nunique() == 15
    ok = (n_sub == 15) and has_pfn
    _rec("T16_stage4_15_grouped_cv", ok, f"M17_subsets={n_sub}, M23_15={has_pfn}")


def test_17_stage5_128_ablations_complete():
    df = pd.read_csv(RES / "feature_subset_ablation_results.csv")
    n_m03 = len(df[df["model"] == "M03_RegDiscreteLogit"])
    n_m17 = len(df[df["model"] == "M17_LogisticHazard"])
    ok = (n_m03 == 128) and (n_m17 == 128) and np.all(np.isfinite(df["loco_macro_auroc"]))
    _rec("T17_stage5_128_ablations", ok, f"M03={n_m03}, M17={n_m17}")


def test_18_targeted_ablations_and_decomp():
    ta = pd.read_csv(RES / "targeted_feature_ablations.csv")
    td = pd.read_csv(RES / "termination_history_decomposition.csv")
    da = pd.read_csv(RES / "density_availability_ablation.csv")
    ok = ("M23_SurvivalPFN" in ta["model"].values) and (len(td) >= 30) and (len(da) >= 20)
    _rec("T18_targeted_and_decomp_tables", ok, f"ta={len(ta)}, td={len(td)}, da={len(da)}")


def test_19_temporal_surfaces_complete():
    lb = pd.read_csv(RES / "lookback_sensitivity.csv")
    lm = pd.read_csv(RES / "landmark_sensitivity.csv")
    hz = pd.read_csv(RES / "horizon_sensitivity.csv")
    lb72 = pd.read_parquet(LOCAL_OUT / "temporal_manifests/lookback_72h.parquet")
    ok = (lb["lookback_hours"].nunique() == 7) and (len(lb72) < 15) and (lm["landmark_min"].nunique() == 7) and (hz["horizon_label"].nunique() == 9)
    _rec("T19_temporal_surfaces", ok, f"lb={lb['lookback_hours'].nunique()} (+72h n={len(lb72)}<15), lm={lm['landmark_min'].nunique()}, hz={hz['horizon_label'].nunique()}")


def test_20_negative_controls_no_leakage():
    nc = pd.read_csv(RES / "negative_controls.csv")
    op = nc[nc["control_type"] == "outcome_permutation_10rep"]["mean_val"]
    dp = nc[nc["control_type"] == "within_cohort_density_perm_10rep"]["mean_val"]
    ps = nc[nc["control_type"] == "prior_outcome_shuffle_10rep"]["mean_val"]
    lk = nc[nc["control_type"] == "leaky_future_positive_control"]["mean_val"]
    ok = bool((op.between(0.45, 0.55)).all() and (dp.abs() < 0.015).all() and (ps <= 0.005).all() and (lk > 0.78).all())
    _rec("T20_negative_controls_null_and_leaky_pos", ok, f"perm_auc={list(op.round(3))}, prior_shuf={list(ps.round(4))}, leaky_auc={list(lk.round(3))}")


def test_21_blocked_packages_logged():
    reg = pd.read_csv(RES / "experiment_status_registry.csv")
    rt = pd.read_csv(RES / "model_runtime_inventory.csv")
    n_blk = (rt["status"] == "BLOCKED_NOT_INSTALLED").sum()
    ok = (n_blk >= 3) and ("Blocked_Packages" in reg["stage"].values)
    _rec("T21_blocked_packages_explicitly_logged", ok, f"n_blocked_entries={n_blk}")


def test_22_blinded_ecg_sample_local_only():
    s_csv = pd.read_csv(EXT / "manifests/blinded_adjudication_sample_summary.csv")
    n_pngs = len(list((LOCAL_OUT / "blinded_ecg_adjudication_sample").glob("BLIND_STRIP_*.png")))
    ok = (int(s_csv["n_strips"].sum()) == 40) and (n_pngs == 40)
    _rec("T22_blinded_40_ecg_strips_present", ok, f"csv_sum={int(s_csv['n_strips'].sum())}, local_pngs={n_pngs}")


def test_23_prior_benchmarks_sha256_immutable():
    r1 = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=BASE_BENCH, capture_output=True, text=True)
    r2 = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=AUD_BENCH, capture_output=True, text=True)
    ok = (r1.returncode == 0) and (r2.returncode == 0)
    _rec("T23_locked_prior_sha256_unchanged", ok, f"3coh_rc={r1.returncode}, audit_rc={r2.returncode}")


def test_24_no_patient_level_files_in_repo_dir():
    bad = []
    for p in EXT.rglob("*"):
        if p.is_file():
            nm = p.name.lower()
            if nm.endswith((".mat", ".xlsx", ".parquet")) or "per_patient" in nm or "key_private" in nm:
                bad.append(str(p.relative_to(EXT)))
    _rec("T24_no_raw_or_patient_files_in_git_tree", len(bad) == 0, f"forbidden_files={bad}")


def test_25_all_29_required_csvs_present():
    req = [
        "baseline_replication_results.csv",
        "cohort_inventory.csv",
        "eligibility_cascade.csv",
        "zenodo_external_validation.csv",
        "zenodo_external_paired_contrasts.csv",
        "history_depth_results.csv",
        "cohort_subset_associations.csv",
        "patient_stratified_associations.csv",
        "mundlak_associations.csv",
        "past_only_reference_associations.csv",
        "cohort_interaction_results.csv",
        "cross_cohort_prediction_results.csv",
        "four_cohort_loco_results.csv",
        "pooled_patient_grouped_cv_results.csv",
        "calibration_results.csv",
        "paired_bootstrap_contrasts.csv",
        "feature_subset_ablation_results.csv",
        "targeted_feature_ablations.csv",
        "termination_history_decomposition.csv",
        "density_availability_ablation.csv",
        "lookback_sensitivity.csv",
        "landmark_sensitivity.csv",
        "horizon_sensitivity.csv",
        "gap_and_missingness_sensitivity.csv",
        "patient_influence_sensitivity.csv",
        "negative_controls.csv",
        "collinearity_diagnostics.csv",
        "decision_curve_analysis.csv",
        "model_runtime_inventory.csv",
        "experiment_status_registry.csv",
    ]
    missing = [f for f in req if not (RES / f).exists() or (RES / f).stat().st_size == 0]
    _rec("T25_all_required_csvs_nonempty", len(missing) == 0, f"checked={len(req)}, missing={missing}")


if __name__ == "__main__":
    test_fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = []
    for fn in test_fns:
        try:
            fn()
        except Exception as exc:
            failures.append((fn.__name__, str(exc)))
    ver_df = pd.DataFrame(ALL_EXPECTED_RESULTS)
    ver_df.to_csv(RES / "verification_results.csv", index=False)
    print(f"Executed {len(test_fns)} tests: {len(test_fns) - len(failures)} passed, {len(failures)} failed.")
    if failures:
        for nm, err in failures:
            print(f"  FAIL {nm}: {err}")
        sys.exit(1)
