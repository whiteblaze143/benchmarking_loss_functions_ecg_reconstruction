#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Verification Suite (20 Checks).
Also verifies prior 4 locked study SHA256SUMS and privacy hygiene.
"""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
RES = SPIT / "results"
FIG = SPIT / "figures"
REP = SPIT / "reports"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"

RESULTS = []


def _rec(tid: str, ok: bool, detail: str):
    RESULTS.append({"test_id": tid, "passed": bool(ok), "detail": detail})
    assert ok, f"{tid} failed: {detail}"


def test_01_exploratory_plan_marked_posthoc():
    txt = (SPIT / "EXPLORATORY_ANALYSIS_PLAN_V1.md").read_text()
    ok = ("Post-Hoc Exploratory Analysis Plan" in txt) and ("990fbe4c" in txt) and ("10.1016/j.hrthm.2026.10.019" in txt)
    _rec("S_01_exploratory_plan_posthoc", ok, "plan exists and states post-hoc provenance")


def test_02_enriched_manifest_734_and_shdb_clinical():
    df = pd.read_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet")
    sh = df[df["cohort"] == "SHDB"]
    non_sh = df[df["cohort"] != "SHDB"]
    ok = (
        (len(df) == 734)
        and (int(sh["f8_lad_mm"].notna().sum()) == len(sh))
        and (int(non_sh["f8_lad_mm"].notna().sum()) == 0)
        and bool((df["prior_dur_complete_sec"].dropna() > 0).all())
    )
    _rec("S_02_enriched_manifest_and_shdb_only", ok, f"n={len(df)}, shdb_clin={sh['f8_lad_mm'].notna().sum()}")


def test_03_boundary_validity_flags_left_censored_and_6h_recency():
    df = pd.read_csv(RES / "prior_episode_boundary_validity.csv")
    p4 = df[df["subset"] == "4Cohort_Pooled"]
    n_comp = int(p4[p4["metric"] == "boundary::complete_both_known"].iloc[0]["n_episodes"])
    n_imp = int(p4[p4["metric"] == "recency::w6h_imputed_no_af_in_6h"].iloc[0]["n_episodes"])
    _rec("S_03_boundary_and_recency_audit", n_comp > 500 and n_imp > 100, f"complete={n_comp}, imputed6h={n_imp}")


def test_04_collinearity_and_density_saturation_present():
    df = pd.read_csv(RES / "collinearity_and_density_saturation.csv")
    v = df[(df["subset"] == "4Cohort_Pooled") & (df["analysis_type"] == "vif_summary")]
    ok = (len(v) == 6) and bool((v["vif_var1"] >= 1.0).all()) and float(v["pct_density_single_run_eq1"].iloc[0]) > 5.0
    _rec("S_04_collinearity_and_saturation", ok, f"pct_single_run_eq1={v['pct_density_single_run_eq1'].iloc[0]:.2f}%")


def test_05_duration_dependence_5_models_converged():
    df = pd.read_csv(RES / "duration_dependence_models.csv")
    p4 = df[df["population"] == "4Cohort_Landmark6m_n734"]
    p3 = df[df["population"] == "3Cohort_NoZenodo_Landmark6m_n618"]
    w4 = p4[p4["model"] == "Weibull"].iloc[0]
    ok = (len(p4) == 5) and (len(p3) == 5) and bool(p4["converged"].all()) and (0.10 < w4["shape_k"] < 1.0) and np.isfinite(w4["shape_k_boot_lo"])
    _rec("S_05_duration_dependence_5models", ok, f"4coh Weibull k={w4['shape_k']:.3f} [{w4['shape_k_boot_lo']:.3f},{w4['shape_k_boot_hi']:.3f}]")


def test_06_weibull_shared_frailty_finite_and_theta_positive():
    df = pd.read_csv(RES / "duration_dependence_models.csv")
    fr = df[df["model"] == "Weibull_SharedFrailty"]
    ok = (len(fr) == 4) and bool((fr["theta_frailty"] > 0).all()) and bool(np.all(np.isfinite(fr["shape_k"])))
    _rec("S_06_shared_frailty_weibull", ok, f"4coh_k={fr.iloc[0]['shape_k']:.3f}, theta={fr.iloc[0]['theta_frailty']:.3f}")


def test_07_conditional_curves_flag_unsupported_24h():
    df = pd.read_csv(RES / "conditional_termination_curves.csv")
    r24 = df[df["landmark_min"] == 1440]
    r6 = df[df["landmark_min"] == 6]
    ok = bool((r24["support_flag_1h"] == "INSUFFICIENT_SUPPORT").all()) and bool((r6["support_flag_1h"] == "SUPPORTED").all()) and bool((r24["support_flag_24h"] == "UNSUPPORTED_HORIZON_OR_SAMPLE").all())
    _rec("S_07_conditional_curves_support_flags", ok, f"rows={len(df)}")


def test_08_physiological_hierarchy_A_to_I_complete():
    df = pd.read_csv(RES / "physiological_hierarchy_cox.csv")
    sub = df[(df["cohort_set"] == "4Cohort") & (df["stratification"] == "CohortStrat_MatchedAll")]
    ok = (len(sub) == 10) and bool(np.all(np.isfinite(sub["hr_d10"]))) and ("3Cohort_NoZenodo" in df["cohort_set"].values)
    _rec("S_08_physiological_hierarchy_complete", ok, f"total_rows={len(df)}")


def test_09_exposure_recovery_interaction_and_sensitivities():
    df = pd.read_csv(RES / "exposure_recovery_interaction.csv")
    req_sens = {"4Cohort_CompletePrior", "3Cohort_NoZenodo_CompletePrior", "4Cohort_CompletePrior_RecGe30s", "4Cohort_CompletePrior_RecGe60s"}
    ok = req_sens.issubset(set(df["sensitivity"].unique())) and bool(np.all(np.isfinite(df["hr_LxR"])))
    _rec("S_09_exposure_recovery_sensitivities", ok, f"rows={len(df)}")


def test_10_exposure_recovery_surface_masks_low_support():
    df = pd.read_csv(RES / "exposure_recovery_surface.csv")
    low = df[df["n_patients"] < 5]
    sup = df[df["support_status"] == "SUPPORTED"]
    ok = (len(df) == 16) and (len(sup) >= 6) and (len(low) == 0 or bool(low["adj_prob_term_60m"].isna().all()))
    _rec("S_10_surface_masks_low_support", ok, f"supported={len(sup)}/16")


def test_11_extended_mundlak_with_and_without_ltafdb_and_zenodo():
    df = pd.read_csv(RES / "extended_mundlak_decomposition.csv")
    subs = set(df["subset"].unique())
    ok = {"4Cohort_All", "4Cohort_NoLTAFDB", "3Cohort_NoZenodo"}.issubset(subs) and ("Mundlak_4Var_FullDecomp" in df["model"].values) and ("Comparator_PastOnly_RunningRef" in df["model"].values)
    _rec("S_11_extended_mundlak_subsets", ok, f"rows={len(df)}")


def test_12_shdb_clinical_sensitivity_complete_case():
    df = pd.read_csv(RES / "shdb_clinical_sensitivity.csv")
    dsub = df[df["population"] == "SHDB_DensityDefined"]
    ok = (len(dsub) == 4) and (dsub["n_episodes"].nunique() == 1) and (dsub["n_patients"].nunique() == 1) and (int(dsub["n_episodes"].iloc[0]) >= 100) and bool(np.all(np.isfinite(dsub["hr"])))
    _rec("S_12_shdb_clinical_sensitivity", ok, f"n_eps={dsub['n_episodes'].iloc[0]}, n_pts={dsub['n_patients'].iloc[0]}")


def test_13_recency_exposure_synthetic_9_vs_66_pct():
    df = pd.read_csv(RES / "recency_exposure_synthetic_check.csv")
    r2 = df[df["tau_label"] == "2h"].iloc[0]
    ok = (abs(r2["early_2h_af_val"] - 0.090) < 0.002) and (abs(r2["recent_2h_af_val"] - 0.665) < 0.002)
    _rec("S_13_synthetic_mtau_2h_exact", ok, f"early={r2['early_2h_af_val']:.4f}, recent={r2['recent_2h_af_val']:.4f}")


def test_14_recency_weighted_nested_loco_benchmark():
    df = pd.read_csv(RES / "recency_weighted_exposure_benchmark.csv")
    ok = (
        ("05_Mtau6h_NestedSelected_Alone" in df["feature_spec"].values)
        and ("09_A5_Plus_NestedMtau" in df["feature_spec"].values)
        and bool(np.all(np.isfinite(df["macro_auroc_corrected"])))
    )
    _rec("S_14_recency_exposure_benchmark", ok, f"rows={len(df)}")


def test_15_corrected_riskset_tv_cox_finite():
    df = pd.read_csv(RES / "corrected_riskset_tv_cox.csv")
    ok = (len(df) == 4) and bool(np.all(np.isfinite(df["tv_d10_x_logstart_hr"]))) and bool(np.all(np.isfinite(df["tv_p"])))
    _rec("S_15_corrected_riskset_tv_cox", ok, f"rows={len(df)}")


def test_16_dynamic_prediction_reports_cohort_counts():
    df = pd.read_csv(RES / "dynamic_prediction_landmarks.csv")
    ok = (
        ("n_cohorts" in df.columns)
        and ("cohorts_included" in df.columns)
        and ("4Cohort_JointMultiLandmark" in df["cohort_set"].values)
        and bool(df["n_episodes"].notna().all())
    )
    _rec("S_16_dynamic_landmarks_transparent", ok, f"rows={len(df)}")


def test_17_all_9_reports_and_4_figure_pairs_exist():
    reps = [
        "ESTIMAND_AND_COVARIATE_AUDIT.md", "PRIOR_EPISODE_BOUNDARY_VALIDITY_REPORT.md",
        "DURATION_DEPENDENCE_REPLICATION.md", "EXPOSURE_RECOVERY_INTERACTION_REPORT.md",
        "CLINICAL_COVARIATE_SENSITIVITY.md", "WITHIN_BETWEEN_PATIENT_DECOMPOSITION.md",
        "RECENCY_WEIGHTED_AF_EXPOSURE_REPORT.md", "DYNAMIC_TERMINATION_MODEL_REPORT.md",
        "HRS_INTERPRETATION_UPDATE.md",
    ]
    figs = ["FigS1_duration_dependence_and_curves", "FigS2_hierarchy_and_exposure_recovery", "FigS3_extended_mundlak_and_clinical", "FigS4_recency_exposure_and_dynamic"]
    mr = [r for r in reps if not (REP / r).is_file() or (REP / r).stat().st_size < 100]
    mf = [f"{s}.{ext}" for s in figs for ext in ("pdf", "png") if not (FIG / f"{s}.{ext}").is_file() or (FIG / f"{s}.{ext}").stat().st_size == 0]
    _rec("S_17_all_9_reports_4_figs_exist", (len(mr) == 0 and len(mf) == 0), f"mr={mr}, mf={mf}")


def test_18_hrs_conclusion_and_endpoint_wording():
    hrs = (REP / "HRS_INTERPRETATION_UPDATE.md").read_text()
    dur = (REP / "DURATION_DEPENDENCE_REPLICATION.md").read_text()
    ok = ("Higher AF density was associated with reduced episode termination hazard" in hrs) and ("annotated AF-to-non-AF transition" in dur)
    _rec("S_18_hrs_conclusion_and_endpoint_honesty", ok, "checked verified HRS text & endpoint")


def test_19_prior_4_sha256_untouched():
    dirs = [
        "experiments/af_termination_survival_benchmark",
        "experiments/zenodo_v6_viability_audit",
        "experiments/af_termination_four_cohort_extension",
        "experiments/af_termination_four_cohort_audit_v2",
    ]
    rcs = [subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=ROOT / d).returncode for d in dirs]
    _rec("S_19_prior_4_studies_untouched", all(rc == 0 for rc in rcs), f"rcs={rcs}")


def test_20_zero_patient_or_raw_files_in_spitaler_git():
    bad = [str(p.relative_to(SPIT)) for p in SPIT.rglob("*") if p.is_file() and (p.name.lower().endswith((".mat", ".xlsx", ".parquet")) or "per_patient" in p.name.lower() or "private" in p.name.lower())]
    _rec("S_20_zero_patient_files_in_git", len(bad) == 0, f"bad={bad}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = []
    for fn in fns:
        try:
            fn()
        except Exception as exc:
            fails.append((fn.__name__, str(exc)))
    pd.DataFrame(RESULTS).to_csv(RES / "verification_spitaler_results.csv", index=False)
    print(f"Spitaler-aligned tests: {len(fns) - len(fails)}/{len(fns)} passed.")
    if fails:
        for n, e in fails:
            print(f"  FAIL {n}: {e}")
        sys.exit(1)
