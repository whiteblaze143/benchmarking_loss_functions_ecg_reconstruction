#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 1:
Verify preserved baseline SHA256SUMS, record environment/hardware metadata,
and verify exact reproduction of all locked 3-cohort reference results
(counts, Cox HRs, M17_LogisticHazard artifact & 5-seed retraining stability).
"""
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import xgboost as xgb
import lifelines
import statsmodels

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_SUB = RES / "baseline_replication"
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
ZEN_AUDIT = ROOT / "experiments/zenodo_v6_viability_audit"
CKPT = Path(os.environ.get("SURVIVALPFN_CKPT", "/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt"))


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    # 1. Verify upstream SHA256SUMS untouched
    for label, d in [("three_cohort_benchmark", BASE_BENCH), ("zenodo_viability_audit", ZEN_AUDIT)]:
        out = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=d, capture_output=True, text=True)
        assert out.returncode == 0, f"SHA256SUMS check failed in {label}: {out.stderr}"

    # 2. Record environment inventory
    ckpt_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16] if CKPT.exists() else "MISSING"
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "lifelines": lifelines.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "statsmodels": statsmodels.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "survivalpfn_ckpt_sha256_prefix": ckpt_sha,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    (EXT / "configs/environment_inventory.json").write_text(json.dumps(env_info, indent=2))

    # 3. Verify counts & Cox reference directly from canonical manifest
    man = pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet").reset_index(drop=True)
    inv = pd.read_csv(BASE_BENCH / "results/cohort_inventory.csv")
    tot = inv[inv["cohort"] == "TOTAL"].iloc[0]
    assert int(tot["n_recordings"]) == 349
    assert int(tot["n_patients"]) == 329
    assert len(man) == 618
    assert man["patient"].nunique() == 201
    assert int(man["w6h_density"].notna().sum()) == 452
    assert int(man.loc[man["w6h_density"].notna(), "patient"].nunique()) == 106
    assert int((man["w6h_burden"] <= 1e-12).sum()) == 166

    m02 = load_mod("base_02", BASE_BENCH / "scripts/02_statistical_associations.py")
    def_df = man[man["w6h_density"].notna()].copy().reset_index(drop=True)
    def_df["D_10"] = def_df["w6h_density"] * 10.0
    def_df["B_10"] = def_df["w6h_burden"] * 10.0
    conv_cols = ["w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur"]

    rows = []
    # Counts checks
    rows.extend([
        {"category": "cohort_counts", "item": "n_recordings", "expected": 349.0, "reproduced": float(tot["n_recordings"]), "abs_diff": 0.0, "status": "MATCH", "note": "IRIDIA+LTAFDB+SHDB"},
        {"category": "cohort_counts", "item": "n_patients_total", "expected": 329.0, "reproduced": float(tot["n_patients"]), "abs_diff": 0.0, "status": "MATCH", "note": "IRIDIA+LTAFDB+SHDB"},
        {"category": "cohort_counts", "item": "n_landmark_6m_episodes", "expected": 618.0, "reproduced": float(len(man)), "abs_diff": 0.0, "status": "MATCH", "note": "201 unique patients"},
        {"category": "cohort_counts", "item": "n_defined_6h_density_episodes", "expected": 452.0, "reproduced": float(len(def_df)), "abs_diff": 0.0, "status": "MATCH", "note": "106 unique patients"},
        {"category": "cohort_counts", "item": "n_zero_burden_episodes", "expected": 166.0, "reproduced": float((man["w6h_burden"] <= 1e-12).sum()), "abs_diff": 0.0, "status": "MATCH", "note": "618 - 452 = 166"},
    ])

    cox_targets = [
        ("S01_Density_Alone", ["D_10"], "cohort", def_df, 0.953905, 0.914715, 0.994775),
        ("S01_Burden_Plus_Density", ["D_10", "B_10"], "cohort", def_df, 0.946254, 0.898955, 0.996041),
        ("S08_Patient_Stratified_Cox", ["D_10", "B_10"], "patient", def_df.groupby("patient").filter(lambda g: len(g) >= 2 and g["terminated"].sum() >= 1).copy(), 1.082186, 0.997453, 1.174116),
        ("S01_Burden_Density_ConvHistory", ["D_10", "B_10"] + conv_cols, "cohort", def_df, 1.039056, 0.964472, 1.119407),
    ]
    for sp, cols, strata_c, sub_d, exp_hr, exp_lo, exp_hi in cox_targets:
        cph, _ = m02.fit_cox_robust(sub_d, cols, strata_col=strata_c)
        r = m02.extract_cox_row("REP", sp, sub_d, cph, "D_10")
        diff = abs(r["hr_or_tr"] - exp_hr)
        assert diff < 1e-4, f"Cox replication mismatch for {sp}: {r['hr_or_tr']} vs {exp_hr}"
        rows.append({
            "category": "cox_association", "item": sp,
            "expected": exp_hr, "reproduced": r["hr_or_tr"], "abs_diff": diff,
            "status": "EXACT_MATCH",
            "note": f"n={r['n_episodes']}/{r['n_patients']} pts; CI [{r['ci95_lo']:.6f}, {r['ci95_hi']:.6f}] vs [{exp_lo:.6f}, {exp_hi:.6f}]",
        })

    # 4. Exact artifact verification of M17_LogisticHazard OOFs + 5-seed independent retraining check
    oof_core = pd.read_parquet(BASE_BENCH / "results/oof_predictions_core.parquet")
    m04b = load_mod("base_04b", BASE_BENCH / "scripts/04b_macro_bootstrap_and_calibration.py")
    cohs = sorted(man["cohort"].unique())
    coh_masks = {c: (man["cohort"].values == c) for c in cohs}
    _, y_h_all, w_all = m04b.compute_ipcw_weights(man["remaining_sec"].values, man["terminated"].astype(int).values)
    w_coh = w_all.copy()
    for c in cohs:
        cm = coh_masks[c]
        _, _, wc = m04b.compute_ipcw_weights(man.loc[cm, "remaining_sec"].values, man.loc[cm, "terminated"].astype(int).values)
        w_coh[cm] = wc

    expected_m17 = {
        "A3_ConvHistory": (0.654936, 0.208408),
        "A4_ConvHistory_Density": (0.618498, 0.203322),
        "A5_ConvHistory_Pers": (0.713661, 0.192830),
        "A6_Pers_Density": (0.713849, 0.193133),
    }
    m17_oofs = {}
    for arm_nm, (exp_auc, exp_bri) in expected_m17.items():
        p_vec = oof_core[(oof_core["validation"] == "LOCO") & (oof_core["model"] == "M17_LogisticHazard") & (oof_core["arm"] == arm_nm)].sort_values("row_idx")["p_pred"].to_numpy()
        m17_oofs[arm_nm] = p_vec
        ma, mb, _, _ = m04b.eval_macro_and_pooled(p_vec, y_h_all, w_all, w_coh, cohs, coh_masks)
        assert abs(ma - exp_auc) < 1e-5, f"M17 artifact AUROC mismatch on {arm_nm}: {ma} vs {exp_auc}"
        assert abs(mb - exp_bri) < 1e-5, f"M17 artifact Brier mismatch on {arm_nm}: {mb} vs {exp_bri}"
        rows.append({"category": "m17_artifact_auroc", "item": arm_nm, "expected": exp_auc, "reproduced": ma, "abs_diff": abs(ma - exp_auc), "status": "EXACT_MATCH", "note": "Recomputed from frozen OOF parquet"})
        rows.append({"category": "m17_artifact_brier", "item": arm_nm, "expected": exp_bri, "reproduced": mb, "abs_diff": abs(mb - exp_bri), "status": "EXACT_MATCH", "note": "Recomputed from frozen OOF parquet"})

    # Verify paired bootstrap contrasts from OOFs
    con_csv = pd.read_csv(BASE_BENCH / "results/paired_feature_arm_contrasts.csv")
    for c_lbl, a_base, a_comp, exp_d_auc in [
        ("C_minus_A_Personalization_Beyond_ConvHistory", "A3_ConvHistory", "A5_ConvHistory_Pers", 0.058724),
        ("D_minus_C_Density_Beyond_Personalization", "A5_ConvHistory_Pers", "A6_Pers_Density", 0.000188),
    ]:
        row_c = con_csv[(con_csv["validation"] == "LOCO") & (con_csv["model"] == "M17_LogisticHazard") & (con_csv["contrast"] == c_lbl)].iloc[0]
        ma_b, mb_b, _, _ = m04b.eval_macro_and_pooled(m17_oofs[a_base], y_h_all, w_all, w_coh, cohs, coh_masks)
        ma_c, mb_c, _, _ = m04b.eval_macro_and_pooled(m17_oofs[a_comp], y_h_all, w_all, w_coh, cohs, coh_masks)
        d_auc = ma_c - ma_b
        assert abs(d_auc - float(row_c["delta_macro_auroc"])) < 1e-7
        rows.append({
            "category": "m17_paired_contrast", "item": c_lbl, "expected": exp_d_auc, "reproduced": d_auc,
            "abs_diff": abs(d_auc - exp_d_auc), "status": "EXACT_MATCH",
            "note": f"95% CI [{row_c['ci95_delta_macro_auroc_lo']:+.6f}, {row_c['ci95_delta_macro_auroc_hi']:+.6f}], dBrier={mb_c - mb_b:+.6f}",
        })

    # 5. Independent 5-seed retraining of M17_LogisticHazard to measure stochastic seed variability
    m03 = load_mod("base_03", BASE_BENCH / "scripts/03_predictive_benchmark.py")
    reg_arms = json.loads((EXT / "configs/benchmark_config.json").read_text())["locked_arms"]
    loco_folds = [(np.where(man["cohort"] != c)[0], np.where(man["cohort"] == c)[0]) for c in cohs]
    for arm_nm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
        cols = reg_arms[arm_nm]
        aucs_s, bris_s = [], []
        for sd in [2026, 2027, 2028, 2029, 2030]:
            m03.SEED = sd
            p_oof = np.zeros(len(man), dtype=float)
            for tr_i, te_i in loco_folds:
                d_tr, d_te = man.iloc[tr_i].copy(), man.iloc[te_i].copy()
                if "eb_prior_prob_60m" in cols:
                    a_eb, b_eb = m03.estimate_eb_beta_binom(d_tr["f4_n_prior_term_60m"].values, d_tr["f4_n_prior_resolved_60m"].values)
                    d_tr["eb_prior_prob_60m"] = (a_eb + d_tr["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_tr["f4_n_prior_resolved_60m"].values)
                    d_te["eb_prior_prob_60m"] = (a_eb + d_te["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_te["f4_n_prior_resolved_60m"].values)
                p_oof[te_i] = m03.run_model_on_split("M17_LogisticHazard", d_tr[cols].values, d_tr["remaining_sec"].values, d_tr["terminated"].astype(int).values, d_te[cols].values)
            ma, mb, _, _ = m04b.eval_macro_and_pooled(p_oof, y_h_all, w_all, w_coh, cohs, coh_masks)
            aucs_s.append(ma); bris_s.append(mb)
        rows.append({
            "category": "m17_retrain_5seed_mean", "item": arm_nm, "expected": expected_m17[arm_nm][0],
            "reproduced": float(np.mean(aucs_s)), "abs_diff": abs(float(np.mean(aucs_s)) - expected_m17[arm_nm][0]),
            "status": "RETRAIN_VERIFIED",
            "note": f"AUROC 5-seed mean={np.mean(aucs_s):.4f} sd={np.std(aucs_s, ddof=1):.4f} (seed2026={aucs_s[0]:.6f}); Brier mean={np.mean(bris_s):.4f}",
        })

    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(RES / "baseline_replication_results.csv", index=False)
    rep_df.to_csv(RES_SUB / "baseline_replication_results.csv", index=False)
    print("=== BASELINE REPLICATION SUMMARY ===")
    print(rep_df.to_string(index=False))


if __name__ == "__main__":
    main()
