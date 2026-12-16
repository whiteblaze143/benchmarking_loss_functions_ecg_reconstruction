#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Step 2c (Level C Bootstrap):
1,000-replicate patient-resampled model-refitting bootstrap for 4-Cohort LOCO
(M03_RegDiscreteLogit & M17_LogisticHazard across A3, A4, A5, A6) using corrected untruncated IPCW
(recomputing G(t) per cohort within every replicate, strict 4-cohort macro requiring all 4 finite,
reporting valid/invalid replicate counts).
"""
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
EXT_LOCAL = ZDIR / "four_cohort_extension_local"

sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(AUD / "scripts"))
from common_survival import LOCKED_ARMS, HORIZON, fit_model_state, predict_model_state
_m01 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01.fast_weighted_auroc_and_briers

ARMS = ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]


def _one_rep_levelC(args):
    rep, mname, df_all, cohs, coh_pts, seed = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + rep)
    boot_dfs = []
    for c in cohs:
        pts_c = coh_pts[c]
        draw = rng.choice(pts_c, size=len(pts_c), replace=True)
        for new_idx, old_pt in enumerate(draw):
            sub_p = df_all[(df_all["cohort"] == c) & (df_all["patient_id"] == old_pt)].copy()
            sub_p["_boot_pt"] = f"{c}:b{new_idx}"
            boot_dfs.append(sub_p)
    bdf = pd.concat(boot_dfs, ignore_index=True)

    aucs_by_arm = {a: [] for a in ARMS}
    bris_by_arm = {a: [] for a in ARMS}
    for c_te in cohs:
        tr = bdf[bdf["cohort"] != c_te].reset_index(drop=True)
        te = bdf[bdf["cohort"] == c_te].reset_index(drop=True)
        t_te = np.maximum(te["remaining_sec"].to_numpy(float), 1e-3)
        ev_te = te["terminated"].to_numpy(int)
        _, y_r, w_r = corrected_ipcw_B_numpy(t_te, ev_te, HORIZON)
        for arm in ARMS:
            try:
                st = fit_model_state(mname, tr, LOCKED_ARMS[arm], seed=2026, device="cpu", horizon=HORIZON)
                p_te, _ = predict_model_state(st, te)
                a_v, b_v, _ = fast_weighted_auroc_and_briers(y_r, w_r, p_te)
            except Exception:
                return None
            if not np.isfinite(a_v):
                return None
            aucs_by_arm[arm].append(a_v)
            bris_by_arm[arm].append(b_v)
    return {a: (float(np.mean(aucs_by_arm[a])), float(np.mean(bris_by_arm[a]))) for a in ARMS}


def main():
    t0 = time.time()
    man4 = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    cohs = sorted(man4["cohort"].unique())
    coh_pts = {c: np.unique(man4.loc[man4["cohort"] == c, "patient_id"].to_numpy()) for c in cohs}
    n_rep = 1000
    pairs = [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
             ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
             ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]

    rows = []
    for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
        print(f"Level C 1,000-rep refit bootstrap: {mname}...", flush=True)
        tasks = [(rep, mname, man4, cohs, coh_pts, 2026) for rep in range(n_rep)]
        valid = []
        with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_one_rep_levelC, tasks):
                if r is not None:
                    valid.append(r)
        n_val = len(valid)
        n_inv = n_rep - n_val
        for arm_b, arm_a, cname in pairs:
            da = np.array([r[arm_b][0] - r[arm_a][0] for r in valid])
            db = np.array([r[arm_b][1] - r[arm_a][1] for r in valid])
            rows.append({
                "benchmark": "4Cohort_LOCO", "bootstrap_level": "Level_C_Refit_1000", "model": mname, "contrast": cname,
                "n_attempted": n_rep, "n_valid": n_val, "invalid_frac": n_inv / n_rep,
                "delta_macro_auroc_mean": float(np.mean(da)),
                "ci_lo": float(np.percentile(da, 2.5)), "ci_hi": float(np.percentile(da, 97.5)),
                "boot_prop_delta_auroc_gt0": float(np.mean(da > 0.0)),
                "delta_brier_std_mean": float(np.mean(db)),
                "brier_ci_lo": float(np.percentile(db, 2.5)), "brier_ci_hi": float(np.percentile(db, 97.5)),
            })
        print(f"  {mname} valid={n_val}/{n_rep} ({time.time()-t0:.1f}s)", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RES / "levelC_refit_bootstrap_1000.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
