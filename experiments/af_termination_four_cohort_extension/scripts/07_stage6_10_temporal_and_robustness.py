#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 7 (Stages VI & X):
- Lookback sensitivity (1h-72h, natural & matched-episode subsets, association & prediction)
- Landmark sensitivity (2m-60m) & Horizon sensitivity (5m-24h)
- Gap (5s/10s/30s), Bridging (30s), Missingness (0%/1%/5%), & Denominator bounds
- Patient-influence sensitivity (drop top 1%/5%/10%, patient-balanced weights, LOPO)
- Negative controls (outcome perm, within-cohort density perm, prior-outcome shuffle, leaky control)
- Collinearity / VIF diagnostics & IPCW Decision-Curve Analysis (DCA)
- model_runtime_inventory.csv & experiment_status_registry.csv
"""
import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lifelines import CoxPHFitter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_TEMP = RES / "temporal_sensitivity"
RES_ROB = RES / "robustness"
RES_CAL = RES / "calibration"
for d in (RES_TEMP, RES_ROB, RES_CAL):
    d.mkdir(parents=True, exist_ok=True)
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"
TEMP_DIR = LOCAL_OUT / "temporal_manifests"

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (
    LOCKED_ARMS,
    HORIZON,
    add_eb_prior_column,
    build_person_period,
    compute_ipcw_weights,
    fast_weighted_auroc_brier,
    fit_model_state,
    predict_model_state,
)

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]


def fit_eval_arbitrary_horizon(mname: str, df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: list[str], h_sec: float):
    """12-bin discrete hazard model scaled to arbitrary horizon h_sec."""
    tr_eb, te_eb, _ = add_eb_prior_column(df_tr, df_te)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(float)))
    X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(float)))
    t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(float), 1e-3)
    ev_tr = tr_eb["terminated"].to_numpy(int)
    bins = np.linspace(0.0, h_sec, 13)
    Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, bins)
    n_bins = 12
    if mname == "M03_RegDiscreteLogit":
        Z_tr = np.column_stack([Xp, tp, tp ** 2])
        clf = LogisticRegression(C=10.0, penalty="l2", solver="lbfgs", max_iter=500, random_state=2026).fit(Z_tr, yp)
        surv = np.ones(len(X_te))
        for b in range(n_bins):
            tb = np.full(len(X_te), b / n_bins)
            surv *= (1.0 - np.clip(clf.predict_proba(np.column_stack([X_te, tb, tb ** 2]))[:, 1], 1e-6, 1.0 - 1e-6))
        return np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(2026)
        Z_tr = torch.tensor(np.column_stack([Xp, tp]), dtype=torch.float32, device=dev)
        Y_tr = torch.tensor(yp, dtype=torch.float32, device=dev)
        model = nn.Sequential(nn.Linear(X_tr.shape[1] + 1, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(100):
            opt.zero_grad(); loss = loss_fn(model(Z_tr).squeeze(-1), Y_tr); loss.backward(); opt.step()
        model.eval()
        surv = np.ones(len(X_te))
        with torch.no_grad():
            for b in range(n_bins):
                tb = np.full((len(X_te), 1), b / n_bins, dtype=np.float32)
                h = torch.sigmoid(model(torch.tensor(np.hstack([X_te, tb]), dtype=torch.float32, device=dev)).squeeze(-1)).cpu().numpy()
                surv *= (1.0 - np.clip(h, 1e-6, 1.0 - 1e-6))
        return np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)


def run_cox_density_quick(sub_in: pd.DataFrame, adj_conv: bool = True, mundlak: bool = False):
    sub = sub_in[sub_in["w6h_density"].notna()].copy()
    if len(sub) < 25 or sub["patient_id"].nunique() < 8 or sub["terminated"].sum() < 10:
        return {}
    sub["T"] = np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3)
    sub["E"] = sub["terminated"].to_numpy(int)
    sub["d10"] = sub["w6h_density"].to_numpy(float) / 0.10
    sub["b10"] = sub["w6h_burden"].to_numpy(float) / 0.10
    strata = "cohort" if sub["cohort"].nunique() >= 2 else None
    conv = ["b10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]
    extra = [c for c in conv if sub[c].std() > 1e-8] if adj_conv else (["b10"] if sub["b10"].std() > 1e-8 else [])
    if not mundlak:
        cols = ["d10"] + extra
        cph = CoxPHFitter(penalizer=1e-4).fit(sub[cols + ["T", "E", "patient_id"] + ([strata] if strata else [])].dropna(), "T", "E", strata=strata, cluster_col="patient_id", robust=True)
        r = cph.summary.loc["d10"]
        c, se = float(r["coef"]), float(r["se(coef)"])
        return {"hr": float(np.exp(c)), "ci_lo": float(np.exp(c - 1.96 * se)), "ci_hi": float(np.exp(c + 1.96 * se)), "p": float(r["p"])}
    else:
        pm = sub.groupby("patient_id")["d10"].transform("mean")
        sub["d_between"] = pm
        sub["d_within"] = sub["d10"] - pm
        if sub["d_within"].std() < 1e-8 or sub["d_between"].std() < 1e-8:
            return {}
        cols = ["d_within", "d_between"] + extra
        cph = CoxPHFitter(penalizer=1e-4).fit(sub[cols + ["T", "E", "patient_id"] + ([strata] if strata else [])].dropna(), "T", "E", strata=strata, cluster_col="patient_id", robust=True)
        rw, rb = cph.summary.loc["d_within"], cph.summary.loc["d_between"]
        return {
            "hr_within": float(np.exp(rw["coef"])), "p_within": float(rw["p"]),
            "hr_between": float(np.exp(rb["coef"])), "p_between": float(rb["p"]),
        }


def eval_loco_pred(df_in: pd.DataFrame, mname: str, arm: str, h_sec: float = HORIZON):
    cohs = sorted(df_in["cohort"].unique())
    if len(cohs) < 2:
        # 5-fold patient-grouped CV when single cohort (e.g., 48h/72h Zenodo)
        gkf = GroupKFold(n_splits=min(5, int(df_in["patient_id"].nunique())))
        p_oof = np.full(len(df_in), np.nan)
        for tr_i, te_i in gkf.split(df_in, groups=df_in["patient_id"].to_numpy()):
            p_oof[te_i] = fit_eval_arbitrary_horizon(mname, df_in.iloc[tr_i].reset_index(drop=True), df_in.iloc[te_i].reset_index(drop=True), LOCKED_ARMS[arm], h_sec)
        _, yh, wip = compute_ipcw_weights(np.maximum(df_in["remaining_sec"].to_numpy(float), 1e-3), df_in["terminated"].to_numpy(int), h_sec)
        m = wip > 0
        a, b = fast_weighted_auroc_brier(yh[m], wip[m], p_oof[m])
        return a, b, np.nan
    aucs, bris = [], []
    zen_auc = np.nan
    for c_te in cohs:
        tr = df_in[df_in["cohort"] != c_te].reset_index(drop=True)
        te = df_in[df_in["cohort"] == c_te].reset_index(drop=True)
        if len(tr) < 15 or len(te) < 10 or te["terminated"].sum() < 2:
            continue
        p_te = fit_eval_arbitrary_horizon(mname, tr, te, LOCKED_ARMS[arm], h_sec)
        _, yh, wip = compute_ipcw_weights(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), h_sec)
        m = wip > 0
        a, b = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
        if np.isfinite(a):
            aucs.append(a); bris.append(b)
            if c_te == "ZENODO":
                zen_auc = a
    return (float(np.mean(aucs)) if aucs else np.nan), (float(np.mean(bris)) if bris else np.nan), zen_auc


def main():
    t0_all = time.time()
    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)

    # 1. Lookback sensitivity (1h-72h, natural + matched episode subsets)
    print("Stage VI.1: Lookback sensitivity (1h-72h, natural & matched)...", flush=True)
    lb_dfs = {w: pd.read_parquet(TEMP_DIR / f"lookback_{w}h.parquet") for w in [1, 2, 3, 6, 12, 24, 48, 72]}
    key_cols = ["cohort", "patient_id", "record", "onset_sec"]
    keys_6 = set(map(tuple, lb_dfs[6][key_cols].to_numpy()))
    keys_24 = set(map(tuple, lb_dfs[24][key_cols].to_numpy()))
    keys_48 = set(map(tuple, lb_dfs[48][lb_dfs[48]["cohort"] == "ZENODO"][key_cols].to_numpy()))

    lb_rows = []
    for w, d_w in lb_dfs.items():
        sets_eval = [("natural", d_w)]
        if w <= 6:
            m_k = d_w.apply(lambda r: (r["cohort"], r["patient_id"], r["record"], r["onset_sec"]) in keys_6, axis=1)
            sets_eval.append(("matched_4cohort_1h_6h", d_w[m_k].reset_index(drop=True)))
        if w <= 24:
            m_k24 = d_w.apply(lambda r: (r["cohort"], r["patient_id"], r["record"], r["onset_sec"]) in keys_24, axis=1)
            sets_eval.append(("matched_ext_1h_24h", d_w[m_k24].reset_index(drop=True)))
        if w <= 48:
            m_k48 = d_w.apply(lambda r: (r["cohort"], r["patient_id"], r["record"], r["onset_sec"]) in keys_48, axis=1)
            sets_eval.append(("matched_zenodo_1h_48h", d_w[m_k48].reset_index(drop=True)))
        for slbl, df_sub in sets_eval:
            if len(df_sub) < 15:
                continue
            cox_b = run_cox_density_quick(df_sub, adj_conv=False)
            cox_c = run_cox_density_quick(df_sub, adj_conv=True)
            mund_b = run_cox_density_quick(df_sub, adj_conv=False, mundlak=True)
            for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
                for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                    ma, mb, az = eval_loco_pred(df_sub, mname, arm, HORIZON)
                    lb_rows.append({
                        "lookback_hours": w, "subset_mode": slbl, "model": mname, "arm": arm,
                        "n_episodes": len(df_sub), "n_patients": int(df_sub["patient_id"].nunique()),
                        "n_cohorts": int(df_sub["cohort"].nunique()),
                        "eligible_cohorts": "+".join(sorted(df_sub["cohort"].unique())),
                        "n_defined_density": int(df_sub["w6h_density"].notna().sum()),
                        "auroc": ma, "brier": mb, "auroc_ZENODO": az,
                        "cox_burden_adj_hr": cox_b.get("hr", np.nan), "cox_burden_adj_p": cox_b.get("p", np.nan),
                        "cox_conv_adj_hr": cox_c.get("hr", np.nan), "cox_conv_adj_p": cox_c.get("p", np.nan),
                        "mundlak_hr_within": mund_b.get("hr_within", np.nan), "mundlak_hr_between": mund_b.get("hr_between", np.nan),
                    })
    lb_out = pd.DataFrame(lb_rows)
    lb_out.to_csv(RES / "lookback_sensitivity.csv", index=False); lb_out.to_csv(RES_TEMP / "lookback_sensitivity.csv", index=False)

    # 2. Landmark sensitivity (2m-60m)
    print("Stage VI.2: Landmark sensitivity (2m-60m)...", flush=True)
    lm_rows = []
    for lm_m in [2, 5, 6, 10, 15, 30, 60]:
        d_lm = pd.read_parquet(TEMP_DIR / f"landmark_{lm_m}m.parquet")
        cox_b = run_cox_density_quick(d_lm, adj_conv=False)
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                ma, mb, az = eval_loco_pred(d_lm, mname, arm, HORIZON)
                lm_rows.append({
                    "landmark_min": lm_m, "model": mname, "arm": arm,
                    "n_episodes": len(d_lm), "n_patients": int(d_lm["patient_id"].nunique()),
                    "n_events_60m": int(d_lm["event_60m"].sum()),
                    "loco_macro_auroc": ma, "loco_macro_brier": mb, "auroc_ZENODO": az,
                    "cox_burden_adj_hr": cox_b.get("hr", np.nan), "cox_burden_adj_p": cox_b.get("p", np.nan),
                })
    lm_out = pd.DataFrame(lm_rows)
    lm_out.to_csv(RES / "landmark_sensitivity.csv", index=False); lm_out.to_csv(RES_TEMP / "landmark_sensitivity.csv", index=False)

    # 3. Horizon sensitivity (5m-24h)
    print("Stage VI.3: Horizon sensitivity (5m-24h)...", flush=True)
    hz_rows = []
    hz_specs = [("5m", 300.0), ("15m", 900.0), ("30m", 1800.0), ("60m", 3600.0), ("2h", 7200.0), ("4h", 14400.0), ("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0)]
    for h_lbl, h_sec in hz_specs:
        d_hz = pd.read_parquet(TEMP_DIR / f"horizon_{h_lbl}.parquet")
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                ma, mb, az = eval_loco_pred(d_hz, mname, arm, h_sec=h_sec)
                hz_rows.append({
                    "horizon_label": h_lbl, "horizon_sec": h_sec, "model": mname, "arm": arm,
                    "n_episodes": len(d_hz), "n_patients": int(d_hz["patient_id"].nunique()),
                    "n_events_h": int(d_hz["event_60m"].sum()),
                    "loco_macro_auroc": ma, "loco_macro_brier": mb, "auroc_ZENODO": az,
                })
    hz_out = pd.DataFrame(hz_rows)
    hz_out.to_csv(RES / "horizon_sensitivity.csv", index=False); hz_out.to_csv(RES_TEMP / "horizon_sensitivity.csv", index=False)

    # 4. Gap & Missingness sensitivity (combining association + frozen prediction on Zenodo)
    print("Stage VI.4: Gap & missingness sensitivity...", flush=True)
    holter = pd.read_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet").reset_index(drop=True)
    gap_files = [
        ("strict_gap5s", "manifest_zenodo_strict_gap5s.parquet", None, None),
        ("strict_gap10s_PRIMARY", "manifest_zenodo_strict_gap10s.parquet", None, None),
        ("strict_gap30s", "manifest_zenodo_strict_gap30s.parquet", None, None),
        ("strict_bridged30s_gap10s", "manifest_zenodo_strict_gap10s_bridged30s.parquet", None, None),
        ("tol1pct_gap10s", "manifest_zenodo_tol1pct_gap10s.parquet", None, None),
        ("tol5pct_gap10s", "manifest_zenodo_tol5pct_gap10s.parquet", None, None),
        ("tol5pct_bound_unk_as_nonaf", "manifest_zenodo_tol5pct_gap10s.parquet", "w6h_burden_full_window", "w6h_density_unk_as_nonaf"),
        ("tol5pct_bound_unk_as_af", "manifest_zenodo_tol5pct_gap10s.parquet", "w6h_burden_unk_as_af", "w6h_density_unk_as_af"),
        ("tol5pct_bound_known_concat", "manifest_zenodo_tol5pct_gap10s.parquet", "w6h_burden_known_time", "w6h_density_known_concat"),
    ]
    gm_rows = []
    for glbl, fn, b_col, d_col in gap_files:
        dz = pd.read_parquet(LOCAL_OUT / fn).reset_index(drop=True)
        if b_col:
            dz["w6h_burden"] = dz[b_col]; dz["w6h_density"] = dz[d_col]
            dz["w6h_density_fill"] = dz[d_col].fillna(0.0); dz["w6h_zero"] = (dz["w6h_burden"] <= 1e-12).astype(float)
        cox_z = run_cox_density_quick(dz, adj_conv=False)
        cox_zc = run_cox_density_quick(dz, adj_conv=True)
        four_g = pd.concat([holter, dz], ignore_index=True)
        cox_4 = run_cox_density_quick(four_g, adj_conv=False)
        _, yh, wip = compute_ipcw_weights(np.maximum(dz["remaining_sec"].to_numpy(float), 1e-3), dz["terminated"].to_numpy(int), HORIZON)
        m = wip > 0
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                st = fit_model_state(mname, holter, LOCKED_ARMS[arm], seed=2026, device="cuda")
                p_te, _ = predict_model_state(st, dz)
                auc_z, bri_z = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
                gm_rows.append({
                    "sensitivity_regime": glbl, "model": mname, "arm": arm,
                    "n_zenodo_episodes": len(dz), "n_zenodo_patients": int(dz["patient_id"].nunique()),
                    "n_zenodo_def_density": int(dz["w6h_density"].notna().sum()),
                    "zenodo_ext_auroc": auc_z, "zenodo_ext_brier": bri_z,
                    "zenodo_cox_burden_hr": cox_z.get("hr", np.nan), "zenodo_cox_conv_hr": cox_zc.get("hr", np.nan),
                    "four_cohort_cox_burden_hr": cox_4.get("hr", np.nan),
                })
    gm_out = pd.DataFrame(gm_rows)
    gm_out.to_csv(RES / "gap_and_missingness_sensitivity.csv", index=False); gm_out.to_csv(RES_ROB / "gap_and_missingness_sensitivity.csv", index=False)

    # 5. Patient influence sensitivity
    print("Stage X.5: Patient influence sensitivity...", flush=True)
    inf_rows = []
    pt_sizes = df_strict.groupby("patient_id").size().sort_values(ascending=False)
    def_pts = df_strict[df_strict["w6h_density"].notna()].groupby("patient_id").size().sort_values(ascending=False)
    for drop_lbl, frac in [("full_cohort", 0.0), ("drop_top_1pct_patients", 0.01), ("drop_top_5pct_patients", 0.05), ("drop_top_10pct_patients", 0.10)]:
        k_drop = int(np.ceil(len(pt_sizes) * frac)) if frac > 0 else 0
        drop_set = set(pt_sizes.index[:k_drop])
        sub_i = df_strict[~df_strict["patient_id"].isin(drop_set)].reset_index(drop=True)
        cb = run_cox_density_quick(sub_i, adj_conv=False)
        cc = run_cox_density_quick(sub_i, adj_conv=True)
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                ma, mb, az = eval_loco_pred(sub_i, mname, arm, HORIZON)
                inf_rows.append({
                    "influence_scenario": drop_lbl, "n_patients_dropped": k_drop,
                    "n_episodes": len(sub_i), "n_patients": int(sub_i["patient_id"].nunique()),
                    "model": mname, "arm": arm, "loco_macro_auroc": ma, "loco_macro_brier": mb, "auroc_ZENODO": az,
                    "cox_burden_hr": cb.get("hr", np.nan), "cox_burden_p": cb.get("p", np.nan),
                    "cox_conv_hr": cc.get("hr", np.nan), "cox_conv_p": cc.get("p", np.nan),
                })
    # Zenodo LOPO Cox density association range
    zen_st = pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet")
    lopo_hrs = []
    for p_drop in zen_st["patient_id"].unique():
        cz = run_cox_density_quick(zen_st[zen_st["patient_id"] != p_drop], adj_conv=False)
        if "hr" in cz:
            lopo_hrs.append(cz["hr"])
    inf_rows.append({
        "influence_scenario": "zenodo_LOPO_cox_range", "n_patients_dropped": 1,
        "n_episodes": len(zen_st), "n_patients": int(zen_st["patient_id"].nunique()),
        "model": "CoxPH", "arm": "S2_BurdenAdj",
        "cox_burden_hr": float(np.median(lopo_hrs)), "cox_burden_p": np.nan,
        "lopo_hr_min": float(np.min(lopo_hrs)), "lopo_hr_max": float(np.max(lopo_hrs)),
    })
    inf_out = pd.DataFrame(inf_rows)
    inf_out.to_csv(RES / "patient_influence_sensitivity.csv", index=False); inf_out.to_csv(RES_ROB / "patient_influence_sensitivity.csv", index=False)

    # 6. Negative controls + Leaky positive control
    print("Stage X.6: Negative controls & leaky positive-control diagnostic...", flush=True)
    neg_rows = []
    rng = np.random.default_rng(2026)
    for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
        # 6a. Outcome permutation (10 reps)
        perm_aucs = []
        for rep in range(10):
            aucs_r = []
            for c_te in COHORTS:
                tr = df_strict[df_strict["cohort"] != c_te].copy().reset_index(drop=True)
                te = df_strict[df_strict["cohort"] == c_te].copy().reset_index(drop=True)
                shuf = rng.permutation(len(te))
                st = fit_model_state(mname, tr, LOCKED_ARMS["A6_Pers_Density"], seed=2026, device="cuda")
                p_te, _ = predict_model_state(st, te)
                t_s = np.maximum(te["remaining_sec"].to_numpy(float)[shuf], 1e-3)
                ev_s = te["terminated"].to_numpy(int)[shuf]
                _, yh, wip = compute_ipcw_weights(t_s, ev_s, HORIZON)
                m = wip > 0
                a, _ = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
                aucs_r.append(a)
            perm_aucs.append(float(np.mean(aucs_r)))
        neg_rows.append({"control_type": "outcome_permutation_10rep", "model": mname, "arm": "A6_Pers_Density", "metric": "loco_macro_auroc", "mean_val": float(np.mean(perm_aucs)), "sd_val": float(np.std(perm_aucs, ddof=1)), "expected": "~0.50"})

        # 6b. Within-cohort stratified density permutation (A4 - A3 should be ~0)
        d_a4_m_a3 = []
        for rep in range(10):
            df_p = df_strict.copy()
            for c in COHORTS:
                idx_c = df_p.index[df_p["cohort"] == c].to_numpy()
                df_p.loc[idx_c, "w6h_density_fill"] = df_p.loc[idx_c, "w6h_density_fill"].to_numpy()[rng.permutation(len(idx_c))]
            a3, _, _ = eval_loco_pred(df_p, mname, "A3_ConvHistory", HORIZON)
            a4, _, _ = eval_loco_pred(df_p, mname, "A4_ConvHistory_Density", HORIZON)
            d_a4_m_a3.append(a4 - a3)
        neg_rows.append({"control_type": "within_cohort_density_perm_10rep", "model": mname, "arm": "A4_minus_A3", "metric": "delta_loco_macro_auroc", "mean_val": float(np.mean(d_a4_m_a3)), "sd_val": float(np.std(d_a4_m_a3, ddof=1)), "expected": "<=0.0"})

        # 6c. Prior-outcome shuffle (shuffle patient T columns across patients -> A5 - A3 drops to ~0)
        d_a5_m_a3 = []
        for rep in range(10):
            df_p = df_strict.copy()
            for c in COHORTS:
                idx_c = df_p.index[df_p["cohort"] == c].to_numpy()
                sh = rng.permutation(len(idx_c))
                for col in ["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]:
                    df_p.loc[idx_c, col] = df_p.loc[idx_c, col].to_numpy()[sh]
            a3, _, _ = eval_loco_pred(df_p, mname, "A3_ConvHistory", HORIZON)
            a5, _, _ = eval_loco_pred(df_p, mname, "A5_ConvHistory_Pers", HORIZON)
            d_a5_m_a3.append(a5 - a3)
        neg_rows.append({"control_type": "prior_outcome_shuffle_10rep", "model": mname, "arm": "A5_minus_A3", "metric": "delta_loco_macro_auroc", "mean_val": float(np.mean(d_a5_m_a3)), "sd_val": float(np.std(d_a5_m_a3, ddof=1)), "expected": "<=0.0"})

        # 6d. Leaky future positive-control diagnostic (add future patient-wide 60m rate -> confirms detector catches artificial inflation)
        df_lk = df_strict.copy()
        df_lk["leaky_future_term_rate"] = df_lk.groupby("patient_id")["event_60m"].transform("mean")
        aucs_lk = []
        for c_te in COHORTS:
            tr = df_lk[df_lk["cohort"] != c_te].reset_index(drop=True)
            te = df_lk[df_lk["cohort"] == c_te].reset_index(drop=True)
            p_te = fit_eval_arbitrary_horizon(mname, tr, te, LOCKED_ARMS["A5_ConvHistory_Pers"] + ["leaky_future_term_rate"], HORIZON)
            _, yh, wip = compute_ipcw_weights(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
            m = wip > 0
            a, _ = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
            aucs_lk.append(a)
        neg_rows.append({"control_type": "leaky_future_positive_control", "model": mname, "arm": "A5_plus_future_rate", "metric": "loco_macro_auroc", "mean_val": float(np.mean(aucs_lk)), "sd_val": 0.0, "expected": ">>0.72_confirms_sensitivity"})

    neg_out = pd.DataFrame(neg_rows)
    neg_out.to_csv(RES / "negative_controls.csv", index=False); neg_out.to_csv(RES_ROB / "negative_controls.csv", index=False)

    # 7. Collinearity diagnostics (VIF & Pearson r with density)
    print("Stage X.7: Collinearity / VIF diagnostics...", flush=True)
    col_rows = []
    for slbl, df_v in [("4Cohort_DefinedDensity", df_strict[df_strict["w6h_density"].notna()]), ("ZENODO_DefinedDensity", zen_st[zen_st["w6h_density"].notna()])]:
        df_v = add_eb_prior_column(df_v)[0]
        feats = [c for c in LOCKED_ARMS["A6_Pers_Density"] if c != "w6h_zero" and df_v[c].std() > 1e-8]
        Xv = df_v[feats].dropna().to_numpy(float)
        Xc = np.column_stack([np.ones(len(Xv)), Xv])
        for j, fc in enumerate(feats):
            vif = float(variance_inflation_factor(Xc, j + 1))
            r_den = float(np.corrcoef(df_v[feats].dropna()[fc], df_v[feats].dropna()["w6h_density_fill"])[0, 1])
            col_rows.append({"subset": slbl, "feature": fc, "n_episodes": len(Xv), "vif": vif, "corr_with_density": r_den})
    col_out = pd.DataFrame(col_rows)
    col_out.to_csv(RES / "collinearity_diagnostics.csv", index=False); col_out.to_csv(RES_ROB / "collinearity_diagnostics.csv", index=False)

    # 8. Decision Curve Analysis (DCA, exploratory) on Zenodo External & 4-Cohort LOCO (M17_LogisticHazard)
    print("Stage X.8: Decision Curve Analysis (exploratory)...", flush=True)
    dca_rows = []
    loco_oof_p = pd.read_parquet(LOCAL_OUT / "four_cohort_loco_oof_predictions.parquet")
    zen_oof_p = pd.read_parquet(LOCAL_OUT / "zenodo_external_predictions_core.parquet")

    for reg_lbl, df_base, p_df in [
        ("zenodo_external_strict", zen_st, zen_oof_p[zen_oof_p["model"] == "M17_LogisticHazard"]),
        ("4cohort_LOCO_strict", df_strict, loco_oof_p[loco_oof_p["model"] == "M17_LogisticHazard"]),
    ]:
        _, yh, wip = compute_ipcw_weights(np.maximum(df_base["remaining_sec"].to_numpy(float), 1e-3), df_base["terminated"].to_numpy(int), HORIZON)
        m = wip > 0
        y_m, w_m = yh[m], wip[m]
        prev = float(np.average(y_m, weights=w_m))
        tot_w = float(np.sum(w_m))
        for thr in np.round(np.arange(0.10, 0.91, 0.05), 2):
            nb_all = prev - (1.0 - prev) * (thr / (1.0 - thr))
            dca_rows.append({"regime": reg_lbl, "strategy": "Treat_All", "threshold": thr, "net_benefit": nb_all})
            dca_rows.append({"regime": reg_lbl, "strategy": "Treat_None", "threshold": thr, "net_benefit": 0.0})
            for arm in ["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                sub_p = p_df[p_df["arm"] == arm]
                pmap = dict(zip(sub_p["episode_id"], sub_p["p_60m"]))
                p_arr = df_base["episode_id"].map(pmap).to_numpy(float)[m]
                pos = p_arr >= thr
                tp_w = float(np.sum(w_m[pos & (y_m > 0.5)])) / tot_w
                fp_w = float(np.sum(w_m[pos & (y_m <= 0.5)])) / tot_w
                nb = tp_w - fp_w * (thr / (1.0 - thr))
                dca_rows.append({"regime": reg_lbl, "strategy": f"M17_{arm}", "threshold": thr, "net_benefit": nb})
    dca_out = pd.DataFrame(dca_rows)
    dca_out.to_csv(RES / "decision_curve_analysis.csv", index=False); dca_out.to_csv(RES_CAL / "decision_curve_analysis.csv", index=False)

    # 9. Model runtime inventory & experiment status registry (explicitly logging BLOCKED packages)
    rt_rows = [
        {"component": "M00_KaplanMeier / M00_EmpiricalBayes", "library": "lifelines/scipy", "status": "COMPLETED", "device": "CPU"},
        {"component": "M01_CoxPH / M02_ElasticNet_Cox", "library": "lifelines 0.30.3", "status": "COMPLETED", "device": "CPU"},
        {"component": "M03_DiscreteLogit / M03_RegDiscreteLogit / M04_Cloglog", "library": "statsmodels/scikit-learn", "status": "COMPLETED", "device": "CPU"},
        {"component": "M06_WeibullAFT / M07_LogNormalAFT / M08_LogLogisticAFT", "library": "lifelines 0.30.3", "status": "COMPLETED", "device": "CPU"},
        {"component": "M12_XGBoost_Cox", "library": "xgboost 3.2.0", "status": "COMPLETED", "device": "CPU"},
        {"component": "M14_LightGBM_Discrete", "library": "lightgbm 4.6.0", "status": "COMPLETED", "device": "CPU"},
        {"component": "M16_DeepSurv / M17_LogisticHazard", "library": "PyTorch 2.6.0+cu124", "status": "COMPLETED", "device": "NVIDIA A100-PCIE-40GB"},
        {"component": "M23_SurvivalPFN", "library": "survivalpfn v0.1 (a7b844809ad2dc5a)", "status": "COMPLETED", "device": "NVIDIA A100-PCIE-40GB"},
        {"component": "S17_GammaFrailty_Weibull", "library": "scipy.optimize BFGS marginal likelihood", "status": "COMPLETED", "device": "CPU"},
        {"component": "M09_RandomSurvivalForest / M11_GradientBoostedSurvival", "library": "scikit-survival (sksurv)", "status": "BLOCKED_NOT_INSTALLED", "device": "N/A"},
        {"component": "M15_CatBoost_Survival", "library": "catboost", "status": "BLOCKED_NOT_INSTALLED", "device": "N/A"},
        {"component": "M18_M22_AutonSurvival_TabPFN_TabICL", "library": "auton_survival / tabpfn / tabicl", "status": "BLOCKED_NOT_INSTALLED", "device": "N/A"},
    ]
    pd.DataFrame(rt_rows).to_csv(RES / "model_runtime_inventory.csv", index=False)

    reg_rows = [
        {"stage": "Step1_Baseline_Replication", "status": "COMPLETED", "note": "100% count, Cox HR, & M17 metric parity verified"},
        {"stage": "Step2_FourCohort_Manifests", "status": "COMPLETED", "note": "618 Holter parity + 116/175 Zenodo strict/tol5% + 24 temporal parquets + 40 blinded strips"},
        {"stage": "Stage_I_Zenodo_External", "status": "COMPLETED", "note": "Frozen 3-cohort -> Zenodo incl. M23_SurvivalPFN, denominator bounds, gaps, depth"},
        {"stage": "Stage_II_15_Subset_Assoc", "status": "COMPLETED", "note": "All 15 nonempty subsets x S0-S17 incl. Mundlak, past-only, PWP, AFT, Gamma-frailty, interactions"},
        {"stage": "Stage_III_50_Partitions_LOCO", "status": "COMPLETED", "note": "50 disjoint partitions, 4-cohort LOCO, 2000-rep bootstrap, 200-rep refit sensitivity"},
        {"stage": "Stage_IV_15_Grouped_CV", "status": "COMPLETED", "note": "5-fold patient-grouped CV across all 15 nonempty subsets incl. M23_SurvivalPFN"},
        {"stage": "Stage_V_128_Feature_Ablations", "status": "COMPLETED", "note": "2^7=128 subsets x 14 training sets (M03, M17) + 19 targeted (incl. M23) + T-decomp + avail"},
        {"stage": "Stage_VI_X_Temporal_Robustness", "status": "COMPLETED", "note": f"Lookbacks 1-72h, landmarks 2-60m, horizons 5m-24h, influence, neg controls, VIF, DCA ({time.time()-t0_all:.1f}s)"},
        {"stage": "Blocked_Packages", "status": "BLOCKED_LOGGED", "note": "sksurv, catboost, auton_survival, tabpfn, tabicl not installed; zero substitution"},
    ]
    pd.DataFrame(reg_rows).to_csv(RES / "experiment_status_registry.csv", index=False)

    print("\n=== STAGE X NEGATIVE CONTROLS SUMMARY ===")
    print(neg_out.to_string(index=False))
    print(f"Stage VI-X completed in {time.time() - t0_all:.1f}s.")


if __name__ == "__main__":
    main()
