#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""
Four-Cohort Extension — Step 3b (Stage I):
Frozen 3-Cohort -> ZENODO External Validation for M23_SurvivalPFN on A100 GPU.
Appends M23_SurvivalPFN rows to zenodo_external_validation.csv,
zenodo_external_paired_contrasts.csv, and history_depth_results.csv.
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
RES = EXT / "results"
RES_SUB = RES / "external_validation"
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
    fast_weighted_auroc_brier,
    patient_bootstrap_ci,
)
from survivalpfn import SurvivalEstimator

EVAL_TIMES = np.linspace(300.0, 3600.0, 12, dtype=np.float32)


def depth_bucket(n_res: float) -> str:
    if n_res == 0:
        return "0"
    if n_res == 1:
        return "1"
    if n_res == 2:
        return "2"
    if 3 <= n_res <= 5:
        return "3-5"
    if 6 <= n_res <= 10:
        return "6-10"
    return ">10"


def run_survivalpfn(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: list[str], ckpt_path: Path):
    tr_eb, te_eb, _ = add_eb_prior_column(df_tr, df_te)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(dtype=float)))
    X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(dtype=float)))
    t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(dtype=np.float32), 1e-3)
    ev_tr = tr_eb["terminated"].to_numpy(dtype=bool)
    est = SurvivalEstimator(model_path=str(ckpt_path), device="cuda")
    est.fit(X=X_tr, T=t_tr, delta=ev_tr)
    surv_curves = np.clip(est.S(X_te, EVAL_TIMES), 1e-4, 1.0 - 1e-4)
    p60 = np.clip(1.0 - surv_curves[:, -1], 1e-4, 1.0 - 1e-4)
    return p60, surv_curves


def main():
    sha_prefix = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    assert sha_prefix == "a7b844809ad2dc5a", f"Unexpected checkpoint hash: {sha_prefix}"
    print(f"Verified SurvivalPFN checkpoint sha256[:16]={sha_prefix}")

    holter = pd.read_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet").reset_index(drop=True)
    eval_sets = {
        "zen_strict_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet").reset_index(drop=True),
        "zen_tol5pct_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_tol5pct_gap10s.parquet").reset_index(drop=True),
        "zen_tol1pct_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_tol1pct_gap10s.parquet").reset_index(drop=True),
        "zen_strict_gap5s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap5s.parquet").reset_index(drop=True),
        "zen_strict_gap30s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap30s.parquet").reset_index(drop=True),
        "zen_bridged30s_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s_bridged30s.parquet").reset_index(drop=True),
    }

    val_rows, con_rows, dep_rows = [], [], []
    preds = {}
    for arm, cols in LOCKED_ARMS.items():
        for ename, df_ev in eval_sets.items():
            p60, surv_curves = run_survivalpfn(holter, df_ev, cols, CKPT)
            preds[(ename, arm)] = p60
            t_ev = np.maximum(df_ev["remaining_sec"].to_numpy(dtype=float), 1e-3)
            ev = df_ev["terminated"].to_numpy(dtype=int)
            pts = df_ev["patient_id"].to_numpy()
            _, yh, wip = compute_ipcw_weights(t_ev, ev, horizon=HORIZON)
            met = patient_bootstrap_ci(pts, yh, wip, p60, n_boot=2000 if ename in ("zen_strict_gap10s", "zen_tol5pct_gap10s") else 500, seed=2026)
            c_idx, ibs = compute_harrell_c_and_ibs(t_ev, ev, surv_curves)
            cens_mask = ~df_ev["censored_before_60m"].to_numpy(dtype=bool)
            bin_mask = (wip > 0) & cens_mask
            auc_bin, bri_bin = fast_weighted_auroc_brier(yh[bin_mask], np.ones(bin_mask.sum()), p60[bin_mask]) if bin_mask.sum() >= 10 else (np.nan, np.nan)
            val_rows.append({
                "eval_regime": ename,
                "model": "M23_SurvivalPFN",
                "arm": arm,
                "seed_mode": f"frozen_{sha_prefix}",
                **met,
                "n_episodes": len(df_ev),
                "n_patients": int(df_ev["patient_id"].nunique()),
                "n_events_60m": int(df_ev["event_60m"].sum()),
                "auroc_binary_resolved": auc_bin,
                "brier_binary_resolved": bri_bin,
                "harrell_c_index": c_idx,
                "ibs_5m_60m": ibs,
            })

    pairs = [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
             ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
             ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]
    for ename in ["zen_strict_gap10s", "zen_tol5pct_gap10s", "zen_strict_gap5s", "zen_strict_gap30s"]:
        df_ev = eval_sets[ename]
        _, yh, wip = compute_ipcw_weights(np.maximum(df_ev["remaining_sec"].to_numpy(float), 1e-3), df_ev["terminated"].to_numpy(int), HORIZON)
        pts = df_ev["patient_id"].to_numpy()
        for arm_b, arm_a, cname in pairs:
            rp = patient_bootstrap_ci(pts, yh, wip, preds[(ename, arm_a)], preds[(ename, arm_b)], n_boot=2000 if "10s" in ename else 500, seed=2026)
            con_rows.append({
                "eval_regime": ename,
                "model": "M23_SurvivalPFN",
                "contrast": cname,
                "arm_base": arm_a,
                "arm_comp": arm_b,
                "auroc_base": rp["auroc"],
                "auroc_comp": rp["auroc_b"],
                "delta_auroc": rp["delta_auroc"],
                "delta_auroc_ci_lo": rp["delta_auroc_ci_lo"],
                "delta_auroc_ci_hi": rp["delta_auroc_ci_hi"],
                "brier_base": rp["brier"],
                "brier_comp": rp["brier_b"],
                "delta_brier": rp["delta_brier"],
                "delta_brier_ci_lo": rp["delta_brier_ci_lo"],
                "delta_brier_ci_hi": rp["delta_brier_ci_hi"],
                "p_boot_delta_auroc_gt0": rp["p_boot_delta_auroc_gt0"],
                "n_episodes": len(df_ev),
                "n_patients": int(df_ev["patient_id"].nunique()),
            })

    df_st = eval_sets["zen_strict_gap10s"].copy()
    df_st["depth_bucket"] = df_st["f4_n_prior_resolved_60m"].map(depth_bucket)
    _, yh_st, wip_st = compute_ipcw_weights(np.maximum(df_st["remaining_sec"].to_numpy(float), 1e-3), df_st["terminated"].to_numpy(int), HORIZON)
    for bkt in ["0", "1", "2", "3-5", "6-10", ">10"]:
        bm = (df_st["depth_bucket"] == bkt).to_numpy() & (wip_st > 0)
        for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
            if bm.sum() < 5 or len(np.unique(yh_st[bm])) < 2:
                auc_b, bri_b = np.nan, np.nan
            else:
                auc_b, bri_b = fast_weighted_auroc_brier(yh_st[bm], wip_st[bm], preds[("zen_strict_gap10s", arm)][bm])
            dep_rows.append({
                "eval_regime": "zen_strict_gap10s",
                "model": "M23_SurvivalPFN",
                "depth_stratum": bkt,
                "arm": arm,
                "n_episodes": int((df_st["depth_bucket"] == bkt).sum()),
                "n_patients": int(df_st.loc[df_st["depth_bucket"] == bkt, "patient_id"].nunique()),
                "n_events_60m": int(df_st.loc[df_st["depth_bucket"] == bkt, "event_60m"].sum()),
                "auroc": auc_b,
                "brier": bri_b,
            })

    # Merge cleanly (replacing any previous M23_SurvivalPFN rows if re-run)
    for fname, new_df in [
        ("zenodo_external_validation.csv", pd.DataFrame(val_rows)),
        ("zenodo_external_paired_contrasts.csv", pd.DataFrame(con_rows)),
        ("history_depth_results.csv", pd.DataFrame(dep_rows)),
    ]:
        base = pd.read_csv(RES / fname)
        base = base[base["model"] != "M23_SurvivalPFN"]
        merged = pd.concat([base, new_df], ignore_index=True)
        merged.to_csv(RES / fname, index=False)
        merged.to_csv(RES_SUB / fname, index=False)

    print("\n=== STRICT ZENODO M23_SurvivalPFN RESULTS ===")
    p_df = pd.DataFrame(val_rows)
    print(p_df[p_df["eval_regime"] == "zen_strict_gap10s"][["arm", "auroc", "auroc_ci_lo", "auroc_ci_hi", "brier", "harrell_c_index", "cal_in_the_large_prob_diff"]].to_string(index=False))


if __name__ == "__main__":
    main()
