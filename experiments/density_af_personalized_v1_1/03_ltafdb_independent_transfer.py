#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF V1.1 Part 3: Genuine LTAFDB-independent external transfer (IRIDIA -> SHDB & SHDB -> IRIDIA)."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
P_DIR = REPO_ROOT / "experiments" / "density_af_personalized"
V1_1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
from importlib import import_module
gf_mod = import_module("01_hierarchical_gamma_frailty")
p1_mod = import_module("01_isolate_bayesian_adaptation")

SEED = 2027
N_BOOT = 1000
CONV_COLS = [
    "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
    "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
]


def main() -> None:
    df_all = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    # Completely exclude LTAFDB from everything!
    df = df_all[df_all["cohort"].isin(["IRIDIA", "SHDB"])].copy().reset_index(drop=True)
    df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    y1h, w1h = p1_mod.compute_ipcw(df, 3600.0)
    transfers = [("IRIDIA_to_SHDB", "IRIDIA", "SHDB"), ("SHDB_to_IRIDIA", "SHDB", "IRIDIA")]

    arms = {
        "01_Ordinary_PE_NoFrailty": (CONV_COLS, "ordinary"),
        "02_GammaFrailty_PriorOnly": (CONV_COLS, "prior"),
        "03_GammaFrailty_PosteriorUpdated_F": (CONV_COLS, "posterior"),
        "04_GammaFrailty_AbsDensity_G": (CONV_COLS + ["w6h_density_fill"], "posterior"),
        "05_GammaFrailty_RelDensity_H": (CONV_COLS + ["rel_density_raw", "has_prior_def_dens"], "posterior"),
        "06_GammaFrailty_AbsAndRelDensity_I": (CONV_COLS + ["w6h_density_fill", "rel_density_raw", "has_prior_def_dens"], "posterior"),
    }

    rng = np.random.default_rng(SEED)
    rows = []
    for t_name, tr_coh, te_coh in transfers:
        tr_idx = np.where(df["cohort"] == tr_coh)[0]
        te_idx = np.where(df["cohort"] == te_coh)[0]
        tr_df = df.iloc[tr_idx]
        delta_tr, lbin_tr = gf_mod.compute_bin_exposure_matrix(tr_df["remaining_sec"].to_numpy(float), tr_df["terminated"].to_numpy(int))
        ev_tr = tr_df["terminated"].to_numpy(float)
        _, pt_codes = np.unique(tr_df["patient"].to_numpy(), return_inverse=True)
        n_pts_tr = int(pt_codes.max() + 1)

        preds_te = {}
        for arm_name, (cols, mode) in arms.items():
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
            X_all = np.zeros((len(df), len(cols)))
            X_all[tr_idx] = X_tr
            X_all[te_idx] = X_te

            if mode == "ordinary":
                g_o, b_o = p1_mod.fit_ordinary_pe(delta_tr, lbin_tr, ev_tr, X_tr)
                S_te = gf_mod.predict_pareto_survival(X_te, g_o, b_o, 1e6, np.zeros(len(te_idx)), np.zeros(len(te_idx)))
            else:
                g_h, b_h, a_h = gf_mod.fit_gamma_frailty_pe(delta_tr, lbin_tr, ev_tr, X_tr, pt_codes, n_pts_tr)
                if mode == "prior":
                    S_te = gf_mod.predict_pareto_survival(X_te, g_h, b_h, a_h, np.zeros(len(te_idx)), np.zeros(len(te_idx)))
                else:
                    # Strictly past-only frailty computed ONLY within test cohort (zero LTAFDB anywhere)
                    N_pr, Lam_pr, _ = gf_mod.compute_strictly_past_frailty(df, X_all, g_h, b_h, a_h)
                    S_te = gf_mod.predict_pareto_survival(X_te, g_h, b_h, a_h, N_pr[te_idx], Lam_pr[te_idx])
            preds_te[arm_name] = 1.0 - S_te[:, 3]

        te_pts = df.loc[te_idx, "patient"].unique()
        pt_to_te = {p: np.where((df["cohort"].to_numpy() == te_coh) & (df["patient"].to_numpy() == p) & (w1h > 0))[0] for p in te_pts}

        for arm_name, p_te in preds_te.items():
            m_te = (df["cohort"].to_numpy() == te_coh) & (w1h > 0)
            for weighting in ["episode_weighted", "patient_weighted"]:
                if weighting == "patient_weighted":
                    sub_pts = df.loc[m_te, "patient"]
                    bw = 1.0 / sub_pts.map(sub_pts.value_counts()).to_numpy(float)
                else:
                    bw = np.ones(int(m_te.sum()))
                wt = w1h[m_te] * bw
                auc = float(roc_auc_score(y1h[m_te], p_te[w1h[te_idx] > 0], sample_weight=wt))
                br = float(np.average((y1h[m_te] - p_te[w1h[te_idx] > 0]) ** 2, weights=wt))

                # 1,000 patient-bootstrap CI for AUROC & Brier
                p_full = np.zeros(len(df))
                p_full[te_idx] = p_te
                auc_b, br_b = [], []
                for _ in range(N_BOOT):
                    sp = rng.choice(te_pts, size=len(te_pts), replace=True)
                    idx = np.concatenate([pt_to_te[p] for p in sp])
                    if len(np.unique(y1h[idx])) < 2:
                        continue
                    wb_i = np.ones(len(idx)) if weighting == "episode_weighted" else np.concatenate([np.full(len(pt_to_te[p]), 1.0 / max(len(pt_to_te[p]), 1)) for p in sp])
                    wt_i = w1h[idx] * wb_i
                    auc_b.append(roc_auc_score(y1h[idx], p_full[idx], sample_weight=wt_i))
                    br_b.append(np.average((y1h[idx] - p_full[idx]) ** 2, weights=wt_i))

                rows.append(dict(
                    transfer=t_name, arm=arm_name, weighting=weighting,
                    n_episodes=int(m_te.sum()), n_patients=len(te_pts),
                    auroc_1h=auc, auroc_ci_low=float(np.percentile(auc_b, 2.5)), auroc_ci_high=float(np.percentile(auc_b, 97.5)),
                    ipcw_brier_1h=br, brier_ci_low=float(np.percentile(br_b, 2.5)), brier_ci_high=float(np.percentile(br_b, 97.5)),
                ))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(V1_1_DIR / "ltafdb_independent_transfer.csv", index=False)

    print("=== V1.1 Part 3: Genuine LTAFDB-Independent External Transfer ===")
    print(res_df[res_df["weighting"] == "episode_weighted"][["transfer", "arm", "auroc_1h", "auroc_ci_low", "auroc_ci_high", "ipcw_brier_1h", "brier_ci_low", "brier_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
