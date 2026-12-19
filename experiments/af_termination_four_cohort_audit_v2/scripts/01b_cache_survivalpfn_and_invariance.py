#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""
Audit V2 — Step 2b:
Cache M23_SurvivalPFN predictions (4-cohort LOCO & Frozen 3-cohort -> Zenodo Strict)
and audit SurvivalPFN prediction invariance to target batch order, batch size, and
unrelated extreme target examples.
"""
import hashlib
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
AUD_LOCAL = ZDIR / "four_cohort_audit_v2_local"
AUD_LOCAL.mkdir(parents=True, exist_ok=True)

CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
SURVIVALPFN_ROOT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/SurvivalPFN")
if SURVIVALPFN_ROOT.exists():
    sys.path.insert(0, str(SURVIVALPFN_ROOT))

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import LOCKED_ARMS, add_eb_prior_column
from survivalpfn import SurvivalEstimator

EVAL_TIMES = np.linspace(300.0, 3600.0, 12, dtype=np.float32)
COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]


def fit_pfn_predict(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: list[str]):
    tr_eb, te_eb, _ = add_eb_prior_column(df_tr, df_te)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(dtype=float)))
    X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(dtype=float)))
    est = SurvivalEstimator(model_path=str(CKPT), device="cuda")
    est.fit(X=X_tr, T=np.maximum(tr_eb["remaining_sec"].to_numpy(np.float32), 1e-3), delta=tr_eb["terminated"].to_numpy(bool))
    surv = np.clip(est.S(X_te, EVAL_TIMES), 1e-4, 1.0 - 1e-4)
    p60 = np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4)
    return p60, surv, est, X_te


def main():
    sha_prefix = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    assert sha_prefix == "a7b844809ad2dc5a", f"Unexpected checkpoint hash: {sha_prefix}"

    hol = pd.read_parquet(EXT_LOCAL / "manifest_holter_3cohort.parquet").reset_index(drop=True)
    zen = pd.read_parquet(EXT_LOCAL / "manifest_zenodo_strict_gap10s.parquet").reset_index(drop=True)
    four = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)

    rows = []
    # 1. Frozen 3-cohort -> Zenodo Strict + 4-Cohort LOCO across A1..A6
    for arm, cols in LOCKED_ARMS.items():
        p_z, s_z, est_z, X_z = fit_pfn_predict(hol, zen, cols)
        df_z = pd.DataFrame({
            "eval_type": "zenodo_external_strict",
            "model": "M23_SurvivalPFN",
            "arm": arm,
            "cohort": zen["cohort"].values,
            "patient_id": zen["patient_id"].values,
            "episode_id": zen["episode_id"].values,
            "p_60m": p_z,
        })
        for k, t_v in enumerate(EVAL_TIMES):
            df_z[f"S_{int(t_v)}"] = s_z[:, k]
        rows.append(df_z)

        # Invariance audit on A5_ConvHistory_Pers
        if arm == "A5_ConvHistory_Pers":
            rng = np.random.default_rng(2026)
            perm = rng.permutation(len(X_z))
            inv_perm = np.argsort(perm)
            s_perm = np.clip(est_z.S(X_z[perm], EVAL_TIMES), 1e-4, 1.0 - 1e-4)[inv_perm]
            s_sub10 = np.clip(est_z.S(X_z[:10], EVAL_TIMES), 1e-4, 1.0 - 1e-4)
            outliers = np.full((10, X_z.shape[1]), 50.0, dtype=float)
            s_out = np.clip(est_z.S(np.vstack([X_z, outliers]), EVAL_TIMES)[:len(X_z)], 1e-4, 1.0 - 1e-4)
            p_z2, s_z2, _, _ = fit_pfn_predict(hol, zen, cols)
            inv_rows = [
                {"check": "target_batch_permutation_invariance", "max_abs_diff_S": float(np.max(np.abs(s_z - s_perm))), "max_abs_diff_p60": float(np.max(np.abs(s_z[:, -1] - s_perm[:, -1])))},
                {"check": "target_subset_10rows_vs_full_invariance", "max_abs_diff_S": float(np.max(np.abs(s_z[:10] - s_sub10))), "max_abs_diff_p60": float(np.max(np.abs(s_z[:10, -1] - s_sub10[:, -1])))},
                {"check": "extreme_outlier_batch_append_invariance", "max_abs_diff_S": float(np.max(np.abs(s_z - s_out))), "max_abs_diff_p60": float(np.max(np.abs(s_z[:, -1] - s_out[:, -1])))},
                {"check": "repeat_fit_deterministic_reproducibility", "max_abs_diff_S": float(np.max(np.abs(s_z - s_z2))), "max_abs_diff_p60": float(np.max(np.abs(p_z - p_z2)))},
            ]
            for r in inv_rows:
                r["passed"] = r["max_abs_diff_p60"] <= 1e-5
                r["ckpt_sha256_prefix"] = sha_prefix
            pd.DataFrame(inv_rows).to_csv(RES / "survivalpfn_invariance_audit.csv", index=False)

        # 4-Cohort LOCO
        for c_te in COHORTS:
            tr = four[four["cohort"] != c_te].reset_index(drop=True)
            te = four[four["cohort"] == c_te].reset_index(drop=True)
            p_l, s_l, _, _ = fit_pfn_predict(tr, te, cols)
            df_l = pd.DataFrame({
                "eval_type": "four_cohort_loco",
                "model": "M23_SurvivalPFN",
                "arm": arm,
                "cohort": te["cohort"].values,
                "patient_id": te["patient_id"].values,
                "episode_id": te["episode_id"].values,
                "p_60m": p_l,
            })
            for k, t_v in enumerate(EVAL_TIMES):
                df_l[f"S_{int(t_v)}"] = s_l[:, k]
            rows.append(df_l)

    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(AUD_LOCAL / "survivalpfn_4cohort_and_zenodo_preds.parquet", index=False)
    print("Cached SurvivalPFN predictions and completed invariance audit.")
    print(pd.read_csv(RES / "survivalpfn_invariance_audit.csv").to_string(index=False))


if __name__ == "__main__":
    main()
