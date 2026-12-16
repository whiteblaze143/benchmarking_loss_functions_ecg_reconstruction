#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""
Four-Cohort Extension — Step 6b (Stage V):
M23_SurvivalPFN on 19 targeted feature ablations across 4-cohort LOCO + Zenodo external.
Merges cleanly into targeted_feature_ablations.csv.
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
RES_ABL = RES / "feature_ablations"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
SURVIVALPFN_ROOT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/SurvivalPFN")
if SURVIVALPFN_ROOT.exists():
    sys.path.insert(0, str(SURVIVALPFN_ROOT))

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import FEATURE_FAMILIES, LOCKED_ARMS, HORIZON, add_eb_prior_column, compute_ipcw_weights, fast_weighted_auroc_brier
from survivalpfn import SurvivalEstimator

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
EVAL_TIMES = np.array([3600.0], dtype=np.float32)


def main():
    sha_prefix = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    assert sha_prefix == "a7b844809ad2dc5a"
    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)

    targeted_specs = [
        ("T01_A1_Burden", LOCKED_ARMS["A1_Burden"]),
        ("T02_A2_Burden_Density", LOCKED_ARMS["A2_Burden_Density"]),
        ("T03_Density_Only", ["w6h_density_fill", "w6h_zero"]),
        ("T04_T_PriorOnly", FEATURE_FAMILIES["T"]),
        ("T05_T_plus_Density", FEATURE_FAMILIES["T"] + FEATURE_FAMILIES["F"]),
        ("T06_A3_ConvHistory", LOCKED_ARMS["A3_ConvHistory"]),
        ("T07_A4_Conv_Density", LOCKED_ARMS["A4_ConvHistory_Density"]),
        ("T08_A5_Conv_Pers", LOCKED_ARMS["A5_ConvHistory_Pers"]),
        ("T09_A6_Full_Pers_Density", LOCKED_ARMS["A6_Pers_Density"]),
        ("T10_A6_minus_Burden", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["B"]]),
        ("T11_A6_minus_Count", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["C"]]),
        ("T12_A6_minus_Recency", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["R"]]),
        ("T13_A6_minus_LastDur", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["D"]]),
        ("T14_A6_minus_LongestShare", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["L"]]),
        ("T17_Recency_plus_Prior", FEATURE_FAMILIES["R"] + FEATURE_FAMILIES["T"]),
        ("T18_Burden_plus_Prior", FEATURE_FAMILIES["B"] + FEATURE_FAMILIES["T"]),
        ("T19_SingleFeatures_BestCheck", ["eb_prior_prob_60m", "w6h_burden", "w6h_density_fill"]),
    ]

    rows = []
    for tname, cols in targeted_specs:
        aucs, bris = {}, {}
        for c_te in COHORTS:
            tr = df_strict[df_strict["cohort"] != c_te].reset_index(drop=True)
            te = df_strict[df_strict["cohort"] == c_te].reset_index(drop=True)
            tr_eb, te_eb, _ = add_eb_prior_column(tr, te)
            imp = SimpleImputer(strategy="median"); sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(float)))
            X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(float)))
            est = SurvivalEstimator(model_path=str(CKPT), device="cuda")
            est.fit(X=X_tr, T=np.maximum(tr_eb["remaining_sec"].to_numpy(np.float32), 1e-3), delta=tr_eb["terminated"].to_numpy(bool))
            p_te = np.clip(1.0 - est.S(X_te, EVAL_TIMES)[:, 0], 1e-4, 1.0 - 1e-4)
            _, yh, wip = compute_ipcw_weights(np.maximum(te_eb["remaining_sec"].to_numpy(float), 1e-3), te_eb["terminated"].to_numpy(int), HORIZON)
            m = wip > 0
            a, b = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
            aucs[c_te] = a; bris[c_te] = b
        rows.append({
            "model": "M23_SurvivalPFN", "ablation_id": tname, "eval_type": "ablation",
            "n_features": len(cols), "loco_macro_auroc": float(np.mean(list(aucs.values()))),
            "loco_macro_brier": float(np.mean(list(bris.values()))),
            "auroc_IRIDIA": aucs["IRIDIA"], "auroc_LTAFDB": aucs["LTAFDB"],
            "auroc_SHDB": aucs["SHDB"], "auroc_ZENODO": aucs["ZENODO"],
        })

    base = pd.read_csv(RES / "targeted_feature_ablations.csv")
    base = base[base["model"] != "M23_SurvivalPFN"]
    merged = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    merged.to_csv(RES / "targeted_feature_ablations.csv", index=False)
    merged.to_csv(RES_ABL / "targeted_feature_ablations.csv", index=False)
    print("Appended M23_SurvivalPFN targeted ablations.")


if __name__ == "__main__":
    main()
