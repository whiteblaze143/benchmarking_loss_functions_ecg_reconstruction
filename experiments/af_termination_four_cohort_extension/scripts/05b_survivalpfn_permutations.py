#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""
Four-Cohort Extension — Step 5b (Stages III & IV):
M23_SurvivalPFN across all 50 disjoint cross-cohort partitions, 4-Cohort LOCO + bootstrap CIs,
and 15 nonempty cohort subsets under 5-fold patient-grouped internal CV.
Merges M23_SurvivalPFN rows cleanly into the Stage III/IV CSVs.
"""
import hashlib
import itertools
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_PERM = RES / "cohort_permutations"
RES_CAL = RES / "calibration"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
SURVIVALPFN_ROOT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/SurvivalPFN")
if SURVIVALPFN_ROOT.exists():
    sys.path.insert(0, str(SURVIVALPFN_ROOT))

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (
    LOCKED_ARMS,
    HORIZON,
    add_eb_prior_column,
    compute_ipcw_weights,
    compute_harrell_c_and_ibs,
    eval_cal_full,
    fast_weighted_auroc_brier,
)
from survivalpfn import SurvivalEstimator

# Reuse exact LOCO & metric helpers from script 05
import importlib.util
_spec = importlib.util.spec_from_file_location("m05", EXT / "scripts/05_stage3_4_permutations_loco_cv.py")
m05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m05)

EVAL_TIMES = np.linspace(300.0, 3600.0, 12, dtype=np.float32)
COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]


def fit_predict_pfn(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: list[str]):
    tr_eb, te_eb, _ = add_eb_prior_column(df_tr, df_te)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(dtype=float)))
    X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(dtype=float)))
    t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(dtype=np.float32), 1e-3)
    ev_tr = tr_eb["terminated"].to_numpy(dtype=bool)
    est = SurvivalEstimator(model_path=str(CKPT), device="cuda")
    est.fit(X=X_tr, T=t_tr, delta=ev_tr)
    surv_curves = np.clip(est.S(X_te, EVAL_TIMES), 1e-4, 1.0 - 1e-4)
    p60 = np.clip(1.0 - surv_curves[:, -1], 1e-4, 1.0 - 1e-4)
    return p60, surv_curves


def main():
    sha_prefix = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    assert sha_prefix == "a7b844809ad2dc5a", f"Unexpected checkpoint hash: {sha_prefix}"

    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    all_subs, train_subs, partitions = m05.gen_subsets_and_partitions()

    part_rows, cal_rows, loco_rows, contrast_rows, cv_rows = [], [], [], [], []
    loco_oof, loco_curves = {}, {}

    print("Running M23_SurvivalPFN across 14 cached training subsets & 50 partitions...")
    for arm, cols in LOCKED_ARMS.items():
        # Cache fitted estimator per training subset!
        cache_fit = {}
        for tr in train_subs:
            df_tr = df_strict[df_strict["cohort"].isin(tr)].reset_index(drop=True)
            tr_eb, _, eb_params = add_eb_prior_column(df_tr)
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(dtype=float)))
            t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(dtype=np.float32), 1e-3)
            ev_tr = tr_eb["terminated"].to_numpy(dtype=bool)
            est = SurvivalEstimator(model_path=str(CKPT), device="cuda")
            est.fit(X=X_tr, T=t_tr, delta=ev_tr)
            cache_fit[tr] = (est, imp, sc, eb_params)

        oof_p = np.full(len(df_strict), np.nan)
        oof_s = np.full((len(df_strict), 12), np.nan)
        for tr, te in partitions:
            est, imp, sc, (a0, b0) = cache_fit[tr]
            df_te_m = df_strict["cohort"].isin(te).to_numpy()
            df_te = df_strict.loc[df_te_m].copy().reset_index(drop=True)
            df_te["eb_prior_prob_60m"] = np.clip(
                (a0 + df_te["f4_n_prior_term_60m"].to_numpy(dtype=float))
                / (a0 + b0 + df_te["f4_n_prior_resolved_60m"].to_numpy(dtype=float)),
                1e-4, 1.0 - 1e-4,
            )
            X_te = sc.transform(imp.transform(df_te[cols].to_numpy(dtype=float)))
            s_te = np.clip(est.S(X_te, EVAL_TIMES), 1e-4, 1.0 - 1e-4)
            p_te = np.clip(1.0 - s_te[:, -1], 1e-4, 1.0 - 1e-4)
            met = m05.eval_partition_metrics(df_te, p_te, s_te)
            tr_s, te_s = "+".join(tr), "+".join(te)
            is_loco = (len(tr) == 3 and len(te) == 1)
            part_rows.append({
                "train_subset": tr_s, "test_subset": te_s,
                "n_train_cohorts": len(tr), "n_test_cohorts": len(te), "is_loco_fold": is_loco,
                "n_train_episodes": int(df_strict["cohort"].isin(tr).sum()), "n_test_episodes": len(df_te),
                "n_test_patients": int(df_te["patient_id"].nunique()), "model": "M23_SurvivalPFN", "arm": arm, **met,
            })
            cal_rows.append({
                "regime": "4cohort_LOCO_fold" if is_loco else "cross_cohort_partition",
                "train_subset": tr_s, "test_subset": te_s, "model": "M23_SurvivalPFN", "arm": arm,
                "mean_obs_60m": met["mean_obs_60m"], "mean_pred_60m": met["mean_pred_60m"],
                "cal_in_the_large_prob_diff": met["cal_in_the_large_prob_diff"],
                "cal_logit_intercept": met["cal_logit_intercept"], "cal_slope": met["cal_slope"], "ece_10bin": met["ece_10bin"],
            })
            if is_loco:
                oof_p[df_te_m] = p_te
                oof_s[df_te_m] = s_te
        loco_oof[arm] = oof_p
        loco_curves[arm] = oof_s

    t_all = np.maximum(df_strict["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev_all = df_strict["terminated"].to_numpy(dtype=int)
    _, yh_all, wip_all = compute_ipcw_weights(t_all, ev_all, HORIZON)
    for arm, p_oof in loco_oof.items():
        bm = m05.loco_macro_pooled_bootstrap(df_strict, p_oof, n_boot=2000, seed=2026)
        c_idx, ibs = compute_harrell_c_and_ibs(t_all, ev_all, loco_curves[arm])
        cal = eval_cal_full(yh_all, wip_all, p_oof)
        coh_aucs = {}
        for c in COHORTS:
            cm = (df_strict["cohort"] == c).to_numpy()
            _, yc, wc = compute_ipcw_weights(t_all[cm], ev_all[cm], HORIZON)
            mc = wc > 0
            coh_aucs[f"auroc_{c}"], _ = fast_weighted_auroc_brier(yc[mc], wc[mc], p_oof[cm][mc])
        loco_rows.append({
            "model": "M23_SurvivalPFN", "arm": arm, "n_episodes": len(df_strict),
            "n_patients": int(df_strict["patient_id"].nunique()), **bm, "harrell_c_index": c_idx, "ibs_5m_60m": ibs, **cal, **coh_aucs,
        })

    for arm_b, arm_a, cname in [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
                                ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
                                ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]:
        pb_res = m05.loco_macro_pooled_bootstrap(df_strict, loco_oof[arm_a], loco_oof[arm_b], n_boot=2000, seed=2026)
        contrast_rows.append({
            "regime": "4cohort_LOCO", "model": "M23_SurvivalPFN", "contrast": cname, "arm_base": arm_a, "arm_comp": arm_b, **pb_res,
        })

    print("Running M23_SurvivalPFN across 15 pooled patient-grouped CV subsets...")
    for sub in all_subs:
        sub_df = df_strict[df_strict["cohort"].isin(sub)].reset_index(drop=True)
        sub_name = "+".join(sub)
        n_pts = int(sub_df["patient_id"].nunique())
        gkf = GroupKFold(n_splits=min(5, n_pts))
        groups = sub_df["patient_id"].to_numpy()
        for arm, cols in LOCKED_ARMS.items():
            p_oof = np.full(len(sub_df), np.nan)
            s_oof = np.full((len(sub_df), 12), np.nan)
            for tr_i, te_i in gkf.split(sub_df, groups=groups):
                p_f, s_f = fit_predict_pfn(sub_df.iloc[tr_i].reset_index(drop=True), sub_df.iloc[te_i].reset_index(drop=True), cols)
                p_oof[te_i] = p_f
                s_oof[te_i] = s_f
            met = m05.eval_partition_metrics(sub_df, p_oof, s_oof)
            cv_rows.append({
                "subset": sub_name, "n_cohorts": len(sub), "n_episodes": len(sub_df), "n_patients": n_pts,
                "n_events_60m": int(sub_df["event_60m"].sum()), "model": "M23_SurvivalPFN", "arm": arm, **met,
            })

    # Merge into CSVs cleanly
    targets = [
        ("cross_cohort_prediction_results.csv", RES_PERM, pd.DataFrame(part_rows)),
        ("four_cohort_loco_results.csv", RES_PERM, pd.DataFrame(loco_rows)),
        ("pooled_patient_grouped_cv_results.csv", RES_PERM, pd.DataFrame(cv_rows)),
        ("paired_bootstrap_contrasts.csv", RES_PERM, pd.DataFrame(contrast_rows)),
        ("calibration_results.csv", RES_CAL, pd.DataFrame(cal_rows)),
    ]
    for fn, sub_dir, new_df in targets:
        base = pd.read_csv(RES / fn)
        base = base[base["model"] != "M23_SurvivalPFN"]
        merged = pd.concat([base, new_df], ignore_index=True)
        merged.to_csv(RES / fn, index=False)
        merged.to_csv(sub_dir / fn, index=False)

    print("\n=== 4-COHORT LOCO M23_SurvivalPFN RESULTS ===")
    print(pd.DataFrame(loco_rows)[["arm", "macro_auroc", "macro_auroc_ci_lo", "macro_auroc_ci_hi", "macro_brier", "auroc_ZENODO", "harrell_c_index"]].to_string(index=False))


if __name__ == "__main__":
    main()
