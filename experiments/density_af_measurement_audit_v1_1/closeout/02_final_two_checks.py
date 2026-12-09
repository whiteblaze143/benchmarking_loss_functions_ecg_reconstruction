#!/home/mithunmanivannan/.venv/bin/python3
"""
Final Two Closeout Checks:
1. Primary contextual Cox (452 -> 449) & Bayesian survival (618 -> 615) excluding the 3 LTAFDB
   episodes whose 6-min landmarks fall in annotated nonAF (preserving full historical stream).
2. Source-level verification of the 27 IRIDIA episodes with terminated=False & adj_post=nonAF.
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
CLOSEOUT_DIR = ROOT / "experiments/density_af_measurement_audit_v1_1/closeout"

sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")
sust_mod = import_module("01_correct_sustained_termination")
spec_mod = import_module("05_corrected_specification_and_claims")
CONV_COLS = iso_mod.CONV_COLS


def main():
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    pv = pd.read_csv(CLOSEOUT_DIR / "primary_618_endpoint_validity.csv")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")

    # =========================================================================
    # CHECK 1: Sensitivity excluding the 3 nonAF-at-landmark LTAFDB episodes
    # =========================================================================
    excl_keys = set(
        zip(
            pv.loc[pv["invalid_nonaf_at_landmark"], "cohort"],
            pv.loc[pv["invalid_nonaf_at_landmark"], "record"],
            pv.loc[pv["invalid_nonaf_at_landmark"], "onset_sec"].round(6),
        )
    )
    print(f"Excluding {len(excl_keys)} nonAF-at-landmark episodes: {sorted(excl_keys)}")
    keep_mask = ~pe.apply(lambda r: (r["cohort"], r["record"], round(float(r["onset_sec"]), 6)) in excl_keys, axis=1)
    assert keep_mask.sum() == 615

    def eval_cox_and_bayes(df_in: pd.DataFrame, target_mask: np.ndarray, label: str):
        # Contextual Cox on defined-density subset of target_mask
        sub_cox = df_in[target_mask].dropna(subset=["remaining_sec", "terminated", "w6h_density", "w6h_burden"]).copy()
        pt = sub_cox.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
        X_c = np.column_stack([
            (sub_cox["w6h_density"] - pt["w6h_density"]) * 10.0,
            pt["w6h_density"] * 10.0,
            (sub_cox["w6h_burden"] - pt["w6h_burden"]) * 10.0,
            pt["w6h_burden"] * 10.0,
        ])
        res = PHReg(sub_cox["remaining_sec"].values, X_c, status=sub_cox["terminated"].astype(int).values,
                    strata=sub_cox["cohort"].values, ties="efron").fit(groups=sub_cox["patient"].values)
        b, cov = res.params, res.cov_params()
        sw, sb = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])

        # Bayesian LOCO: preserve full df_in for historical updates, evaluate on target_mask!
        coh_levels = sorted(df_in["cohort"].unique().tolist())
        d_1h = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[k + 1]) - gf_mod.BIN_EDGES_H[k]) for k in range(len(gf_mod.BIN_EDGES_H) - 1)])
        p_ord, p_pri, p_pos = np.zeros(len(df_in)), np.zeros(len(df_in)), np.zeros(len(df_in))
        y_ev, w_ev = np.zeros(len(df_in)), np.zeros(len(df_in))
        for c in coh_levels:
            tr = np.where((df_in["cohort"] != c) & target_mask)[0]
            te = np.where((df_in["cohort"] == c) & target_mask)[0]
            y_te, w_te = sust_mod.compute_ipcw_split(df_in["remaining_sec"].iloc[te].to_numpy(float), df_in["terminated"].iloc[te].to_numpy(bool), 3600.0)
            y_ev[te], w_ev[te] = y_te, w_te

            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df_in[CONV_COLS].iloc[tr]))
            X_te = sc.transform(imp.transform(df_in[CONV_COLS].iloc[te]))
            X_all = sc.transform(imp.transform(df_in[CONV_COLS]))

            d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df_in["remaining_sec"].iloc[tr].to_numpy(float), df_in["terminated"].iloc[tr].to_numpy(int))
            ev_tr = df_in["terminated"].iloc[tr].to_numpy(int)
            pt_tr, pt_u = pd.factorize(df_in["patient"].iloc[tr])
            g_gf, b_gf, a_gf, _ = spec_mod.fit_gamma_frailty_pe_checked(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
            g_ord, b_ord, _ = spec_mod.fit_ordinary_pe_checked(d_tr, lb_tr, ev_tr, X_tr)

            # Historical update uses ALL df_in episodes in same record with offset <= onset
            Np, Lp, _ = gf_mod.compute_strictly_past_frailty(df_in, X_all, g_gf, b_gf, a_gf)
            Lam_new = np.exp(np.clip(X_te @ b_gf, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_gf, -12.0, 8.0)))
            p_pos[te] = 1.0 - ((a_gf + Lp[te]) / (a_gf + Lp[te] + Lam_new)) ** (a_gf + Np[te])
            p_pri[te] = 1.0 - (a_gf / (a_gf + Lam_new)) ** a_gf
            p_ord[te] = 1.0 - np.exp(-np.exp(np.clip(X_te @ b_ord, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_ord, -12.0, 8.0))))

        def macro(p_arr):
            aucs = [sust_mod.weighted_auc(y_ev[(df_in["cohort"] == c) & target_mask], p_arr[(df_in["cohort"] == c) & target_mask], w_ev[(df_in["cohort"] == c) & target_mask]) for c in coh_levels]
            brs = [sust_mod.ipcw_brier(y_ev[(df_in["cohort"] == c) & target_mask], p_arr[(df_in["cohort"] == c) & target_mask], w_ev[(df_in["cohort"] == c) & target_mask]) for c in coh_levels]
            return float(np.mean(aucs)), float(np.mean(brs))

        oa, ob = macro(p_ord)
        pa, pb = macro(p_pri)
        ba, bb = macro(p_pos)
        return {
            "label": label, "n_targets": int(target_mask.sum()), "n_def_dens": len(sub_cox),
            "hr_within": float(np.exp(b[0])), "p_within": float(2 * norm.sf(abs(b[0] / sw))),
            "hr_between": float(np.exp(b[1])), "p_between": float(2 * norm.sf(abs(b[1] / sb))),
            "ord_auroc": oa, "ord_brier": ob,
            "bayes_prior_auroc": pa, "bayes_prior_brier": pb,
            "bayes_post_auroc": ba, "bayes_post_brier": bb,
            "delta_adapt_auroc": ba - oa, "delta_adapt_brier": bb - ob,
        }

    r_all = eval_cox_and_bayes(pe, np.ones(len(pe), dtype=bool), "all_618_primary")
    r_ex3 = eval_cox_and_bayes(pe, keep_mask.to_numpy(), "excl_3_nonAF_landmark_615")
    sens_df = pd.DataFrame([r_all, r_ex3])
    sens_df.to_csv(CLOSEOUT_DIR / "excl_3_nonaf_landmark_sensitivity.csv", index=False)
    print("\n--- Check 1: Sensitivity Excluding 3 nonAF-at-landmark Episodes ---")
    print(sens_df.to_string(index=False))

    # =========================================================================
    # CHECK 2: Verify the 27 IRIDIA episodes with terminated=False & adj_post=nonAF
    # =========================================================================
    ir27 = pv[(~pv["terminated"]) & (pv["adjacent_post_offset_rhythm"] == "nonAF")].copy()
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ir27_rows = []
    for _, r in ir27.iterrows():
        rec_end = float(rec_ends[(r["cohort"], r["record"])])
        g = ri[(ri["cohort"] == r["cohort"]) & (ri["record"] == r["record"])].sort_values("start_sec")
        after = g[g["start_sec"] >= r["orig_offset_sec"] - 1e-6]
        after_dur = float(after["dur_sec"].sum())
        rem_to_rec_end = rec_end - r["orig_offset_sec"]
        rem_from_lm = r["orig_offset_sec"] - r["landmark_sec"]
        ir27_rows.append({
            "index_episode_id": r["index_episode_id"], "record": r["record"],
            "onset_sec": r["onset_sec"], "offset_sec": r["orig_offset_sec"],
            "rec_end_sec": rec_end, "dist_to_rec_end_sec": rem_to_rec_end,
            "n_intervals_after_offset": len(after),
            "after_rhythm_classes": "|".join(after["rhythm_class"].astype(str).unique()),
            "rem_from_landmark_sec": rem_from_lm,
            "within_1h_horizon": rem_from_lm <= 3600.0,
        })
    ir27_df = pd.DataFrame(ir27_rows)
    ir27_df.to_csv(CLOSEOUT_DIR / "iridia_27_censored_nonaf_audit.csv", index=False)
    print(f"\n--- Check 2: 27 IRIDIA Censored-with-nonAF Episodes ---")
    print(f"Count: {len(ir27_df)}, within 1h horizon: {int(ir27_df['within_1h_horizon'].sum())}")
    print(f"dist_to_rec_end_sec: min={ir27_df['dist_to_rec_end_sec'].min():.4f}s, median={ir27_df['dist_to_rec_end_sec'].median():.4f}s, max={ir27_df['dist_to_rec_end_sec'].max():.4f}s")
    print(f"after_rhythm_classes: {ir27_df['after_rhythm_classes'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
