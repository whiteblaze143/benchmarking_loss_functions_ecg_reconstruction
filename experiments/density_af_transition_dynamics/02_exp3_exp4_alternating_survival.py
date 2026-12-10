#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiments 3 & 4: Matched Alternating Gap-Time Survival (Transition T: AF->nonAF
and Transition R: nonAF->AF), Joint Transition-Specific Contrast Model (H1B & H1W),
Conventional-History Adjustment, Bridging Sensitivities, and Balance vs Activity.
Outputs in experiments/density_af_transition_dynamics/:
  - matched_transition_manifest.parquet
  - transition_specific_cox_models.csv
  - joint_transition_contrasts.csv
  - transition_balance_activity_results.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics"

sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
spec_mod = import_module("05_corrected_specification_and_claims")

SEED = 2027
N_BOOT = 2000


def build_transition_manifest(ri: pd.DataFrame, runs_g0: pd.DataFrame, exp_df: pd.DataFrame):
    """Build Transition T (AF->nonAF) and Transition R (nonAF->AF) from P1 defined-density episodes."""
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    p1_def = exp_df[exp_df["active_af_at_landmark"] & exp_df["w6h_density"].notna()].copy().reset_index(drop=True)
    rows = []
    for _, r in p1_def.iterrows():
        coh, rec = r["cohort"], r["record"]
        ep_id = f"{coh}:{rec}:{r['run_id']}"
        base = {
            "ep_id": ep_id, "cohort": coh, "record": rec, "patient": r["patient"],
            "onset_sec": float(r["onset_sec"]), "offset_sec": float(r["offset_sec"]),
            "w6h_density": float(r["w6h_density"]), "w6h_burden": float(r["w6h_burden"]),
            "w6h_log_runs": float(r["w6h_log_runs"]), "w6h_log_recency": float(r["w6h_log_recency"]),
            "w6h_longest_share_fill": float(r["w6h_longest_share_fill"]),
            "log_exact_last_dur": float(r["log_exact_last_dur"]),
            "index_terminated": bool(r["terminated"]),
        }
        # Transition T: AF -> nonAF (from 6-min landmark)
        rows.append({
            **base, "transition_type": "T_termination",
            "time_sec": max(1e-3, float(r["remaining_sec"])),
            "event": int(r["terminated"]),
        })

        # Transition R: nonAF -> AF (from observed offset_sec, censored at unknown or rec_end)
        if bool(r["terminated"]):
            t_off = float(r["offset_sec"])
            rec_end = float(rec_ends[(coh, rec)])
            g_ri = ri_by_rec[(coh, rec)]
            g_runs = runs_by_rec[(coh, rec)]
            # First unknown after t_off
            unk_after = g_ri[(g_ri["rhythm"] == "unknown") & (g_ri["end_sec"] > t_off + 1e-6)]
            t_unk = float(unk_after.iloc[0]["start_sec"]) if len(unk_after) else rec_end
            t_unk = max(t_off, t_unk)
            # First genuine AF onset (harmonized runs_g0) after t_off
            af_after = g_runs[g_runs["onset_sec"] > t_off + 1e-6]
            t_af = float(af_after.iloc[0]["onset_sec"]) if len(af_after) else rec_end
            if t_af < min(t_unk, rec_end) - 1e-6:
                ev_r = 1
                gap_sec = max(1e-3, t_af - t_off)
            else:
                ev_r = 0
                gap_sec = max(1e-3, min(t_unk, rec_end) - t_off)
            rows.append({
                **base, "transition_type": "R_reinitiation",
                "time_sec": gap_sec,
                "event": ev_r,
            })

    m_df = pd.DataFrame(rows)
    m_df.to_parquet(OUT_DIR / "matched_transition_manifest.parquet", index=False)
    return m_df


def fit_single_cox(df: pd.DataFrame, extra_cols: list[str] | None = None):
    d = df.dropna(subset=["time_sec", "event", "w6h_density", "w6h_burden"] + (extra_cols or [])).copy().reset_index(drop=True)
    d = d[d["time_sec"] > 0].copy()
    pt = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d["D_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
    d["D_B"] = pt["w6h_density"] * 10.0
    d["B_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
    d["B_B"] = pt["w6h_burden"] * 10.0
    X_l = [d[["D_W", "D_B", "B_W", "B_B"]].values]
    if extra_cols:
        X_l.append(d[extra_cols].values)
    X = np.hstack(X_l)
    cond = float(np.linalg.cond(X))
    res = PHReg(d["time_sec"].values, X, status=d["event"].astype(int).values, strata=d["cohort"].values, ties="efron").fit(groups=d["patient"].values)
    b, cov = res.params, res.cov_params()
    sw, sb = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    return {
        "n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d["event"].sum()), "cond_num": cond,
        "beta_W": float(b[0]), "se_W": sw, "hr_W": float(np.exp(b[0])),
        "ci_W_lo": float(np.exp(b[0] - 1.96 * sw)), "ci_W_hi": float(np.exp(b[0] + 1.96 * sw)),
        "p_W": float(2 * norm.sf(abs(b[0] / sw))) if sw > 0 else np.nan,
        "beta_B": float(b[1]), "se_B": sb, "hr_B": float(np.exp(b[1])),
        "ci_B_lo": float(np.exp(b[1] - 1.96 * sb)), "ci_B_hi": float(np.exp(b[1] + 1.96 * sb)),
        "p_B": float(2 * norm.sf(abs(b[1] / sb))) if sb > 0 else np.nan,
    }


def fit_joint_stacked_cox(df_stack: pd.DataFrame, extra_cols: list[str] | None = None, do_boot: bool = False):
    """
    Stack T_termination & R_reinitiation with strata = cohort x transition_type
    and transition-specific D_W, D_B, B_W, B_B.
    """
    d = df_stack.dropna(subset=["time_sec", "event", "w6h_density", "w6h_burden"] + (extra_cols or [])).copy().reset_index(drop=True)
    # Compute patient means across each transition_type separately (or overall patient mean)
    # Using patient's own mean within each transition_type ensures orthogonal W/B per transition
    pt = d.groupby(["patient", "transition_type"])[["w6h_density", "w6h_burden"]].transform("mean")
    d["D_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
    d["D_B"] = pt["w6h_density"] * 10.0
    d["B_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
    d["B_B"] = pt["w6h_burden"] * 10.0

    is_T = (d["transition_type"] == "T_termination").astype(float).values
    is_R = 1.0 - is_T
    X_cols = [
        d["D_W"].values * is_T, d["D_B"].values * is_T, d["B_W"].values * is_T, d["B_B"].values * is_T,
        d["D_W"].values * is_R, d["D_B"].values * is_R, d["B_W"].values * is_R, d["B_B"].values * is_R,
    ]
    if extra_cols:
        for ec in extra_cols:
            X_cols.append(d[ec].values * is_T)
            X_cols.append(d[ec].values * is_R)
    X = np.column_stack(X_cols)
    strata = (d["cohort"] + "_" + d["transition_type"]).values
    res = PHReg(d["time_sec"].values, X, status=d["event"].astype(int).values, strata=strata, ties="efron").fit(groups=d["patient"].values)
    b, cov = res.params, res.cov_params()

    # Indices: 0=D_W_T, 1=D_B_T, 4=D_W_R, 5=D_B_R
    diff_B = float(b[1] - b[5])
    var_diff_B = float(cov[1, 1] + cov[5, 5] - 2.0 * cov[1, 5])
    se_diff_B = np.sqrt(var_diff_B) if var_diff_B > 0 else np.nan
    p_diff_B = float(2 * norm.sf(abs(diff_B / se_diff_B))) if np.isfinite(se_diff_B) else np.nan

    diff_W = float(b[0] - b[4])
    var_diff_W = float(cov[0, 0] + cov[4, 4] - 2.0 * cov[0, 4])
    se_diff_W = np.sqrt(var_diff_W) if var_diff_W > 0 else np.nan
    p_diff_W = float(2 * norm.sf(abs(diff_W / se_diff_W))) if np.isfinite(se_diff_W) else np.nan

    # Balance & Activity effects (Exp 4): balance = beta_R - beta_T, activity = 0.5*(beta_R + beta_T)
    bal_B = float(b[5] - b[1])
    act_B = float(0.5 * (b[5] + b[1]))
    se_act_B = float(0.5 * np.sqrt(cov[5, 5] + cov[1, 1] + 2.0 * cov[5, 1]))
    bal_W = float(b[4] - b[0])
    act_W = float(0.5 * (b[4] + b[0]))
    se_act_W = float(0.5 * np.sqrt(cov[4, 4] + cov[0, 0] + 2.0 * cov[4, 0]))

    out = {
        "n_rows": len(d), "n_pt": int(d["patient"].nunique()),
        "beta_D_B_T": float(b[1]), "beta_D_B_R": float(b[5]),
        "diff_B_T_minus_R": diff_B, "se_diff_B": float(se_diff_B), "p_diff_B": p_diff_B,
        "beta_D_W_T": float(b[0]), "beta_D_W_R": float(b[4]),
        "diff_W_T_minus_R": diff_W, "se_diff_W": float(se_diff_W), "p_diff_W": p_diff_W,
        "bal_B": bal_B, "se_bal_B": float(se_diff_B), "p_bal_B": p_diff_B,
        "act_B": act_B, "se_act_B": se_act_B, "p_act_B": float(2 * norm.sf(abs(act_B / se_act_B))),
        "bal_W": bal_W, "se_bal_W": float(se_diff_W), "p_bal_W": p_diff_W,
        "act_W": act_W, "se_act_W": se_act_W, "p_act_W": float(2 * norm.sf(abs(act_W / se_act_W))),
    }

    if do_boot:
        rng = np.random.default_rng(SEED)
        cohs = sorted(d["cohort"].unique())
        pts_by_c = {c: d.loc[d["cohort"] == c, "patient"].unique() for c in cohs}
        pt_idx = {p: np.where(d["patient"].values == p)[0] for p in d["patient"].unique()}
        b_dB, b_dW, b_actB = [], [], []
        for _ in range(N_BOOT):
            bi, pids = [], []
            k_pt = 0
            for c in cohs:
                for pt_id in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                    ix = pt_idx[pt_id]
                    bi.extend(ix)
                    pids.extend([k_pt] * len(ix))
                    k_pt += 1
            bi = np.array(bi, dtype=int)
            db = d.iloc[bi].copy()
            db["b_pt"] = pids
            ptb = db.groupby(["b_pt", "transition_type"])[["w6h_density", "w6h_burden"]].transform("mean")
            dw = (db["w6h_density"] - ptb["w6h_density"]) * 10.0
            dB = ptb["w6h_density"] * 10.0
            bw = (db["w6h_burden"] - ptb["w6h_burden"]) * 10.0
            bB = ptb["w6h_burden"] * 10.0
            it = (db["transition_type"] == "T_termination").astype(float).values
            ir = 1.0 - it
            Xb = np.column_stack([dw * it, dB * it, bw * it, bB * it, dw * ir, dB * ir, bw * ir, bB * ir])
            try:
                rb = PHReg(db["time_sec"].values, Xb, status=db["event"].astype(int).values,
                           strata=(db["cohort"] + "_" + db["transition_type"]).values, ties="efron").fit()
                pb = rb.params
                if np.all(np.isfinite(pb)):
                    b_dB.append(pb[1] - pb[5])
                    b_dW.append(pb[0] - pb[4])
                    b_actB.append(0.5 * (pb[5] + pb[1]))
            except Exception:
                pass
        out["boot_n_finite"] = len(b_dB)
        out["boot_diff_B_lo"] = float(np.percentile(b_dB, 2.5))
        out["boot_diff_B_hi"] = float(np.percentile(b_dB, 97.5))
        out["boot_diff_W_lo"] = float(np.percentile(b_dW, 2.5))
        out["boot_diff_W_hi"] = float(np.percentile(b_dW, 97.5))
        out["boot_act_B_lo"] = float(np.percentile(b_actB, 2.5))
        out["boot_act_B_hi"] = float(np.percentile(b_actB, 97.5))
    return out


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    m_df = build_transition_manifest(ri, runs_g0, exp_df)
    m_T = m_df[m_df["transition_type"] == "T_termination"].copy()
    m_T_obs = m_T[m_T["index_terminated"]].copy()
    m_R = m_df[m_df["transition_type"] == "R_reinitiation"].copy()
    print(f"Transition manifest: T_full={len(m_T)} ({m_T['patient'].nunique()} pts, {m_T['event'].sum()} ev), "
          f"T_obs={len(m_T_obs)}, R={len(m_R)} ({m_R['patient'].nunique()} pts, {m_R['event'].sum()} ev)")

    # Fit transition-specific Cox models
    conv_cols = ["log_exact_last_dur", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill"]
    cox_rows = []
    for scope, d_s, ex in [
        ("T_termination_full_eligible", m_T, None),
        ("T_termination_matched_obs_only", m_T_obs, None),
        ("R_reinitiation_from_offset", m_R, None),
        ("T_termination_conv_adj", m_T, conv_cols),
        ("R_reinitiation_conv_adj", m_R, conv_cols),
    ]:
        r_c = fit_single_cox(d_s, extra_cols=ex)
        cox_rows.append({"model": scope, **r_c})
    cox_df = pd.DataFrame(cox_rows)
    cox_df.to_csv(OUT_DIR / "transition_specific_cox_models.csv", index=False)
    print("\n=== TRANSITION-SPECIFIC COX MODELS ===")
    print(cox_df[["model", "n_ep", "n_pt", "n_ev", "hr_W", "p_W", "hr_B", "p_B"]].to_string(index=False))

    # Joint stacked transition contrasts + balance/activity
    j_full = fit_joint_stacked_cox(m_df, do_boot=True)
    j_matched = fit_joint_stacked_cox(m_df[m_df["index_terminated"]].copy(), do_boot=False)
    j_conv = fit_joint_stacked_cox(m_df, extra_cols=conv_cols, do_boot=False)

    # Bridging sensitivities (30s and 60s)
    b30_df = spec_mod.build_ri_episodes(ri, 30.0)
    b60_df = spec_mod.build_ri_episodes(ri, 60.0)
    # Build T and R for b30 and b60
    def stack_from_ri_ep(df_ep):
        d_ep = df_ep[df_ep["w6h_density"].notna()].copy()
        rows_s = []
        rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
        ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
        for _, rr in d_ep.iterrows():
            base = {"cohort": rr["cohort"], "patient": rr["patient"], "w6h_density": rr["w6h_density"], "w6h_burden": rr["w6h_burden"]}
            rows_s.append({**base, "transition_type": "T_termination", "time_sec": max(1e-3, float(rr["remaining_sec"])), "event": int(rr["terminated"])})
            if bool(rr["terminated"]):
                t_off = float(rr["offset_sec"])
                rec_end = float(rec_ends[(rr["cohort"], rr["record"])])
                g_ri = ri_by_rec[(rr["cohort"], rr["record"])]
                unk_a = g_ri[(g_ri["rhythm"] == "unknown") & (g_ri["end_sec"] > t_off + 1e-6)]
                t_unk = float(unk_a.iloc[0]["start_sec"]) if len(unk_a) else rec_end
                af_a = g_ri[(g_ri["rhythm"] == "AF") & (g_ri["start_sec"] > t_off + 1e-6)]
                t_af = float(af_a.iloc[0]["start_sec"]) if len(af_a) else rec_end
                ev_r = 1 if t_af < min(t_unk, rec_end) - 1e-6 else 0
                gap_r = max(1e-3, (t_af if ev_r else min(t_unk, rec_end)) - t_off)
                rows_s.append({**base, "transition_type": "R_reinitiation", "time_sec": gap_r, "event": ev_r})
        return pd.DataFrame(rows_s)

    j_b30 = fit_joint_stacked_cox(stack_from_ri_ep(b30_df), do_boot=False)
    j_b60 = fit_joint_stacked_cox(stack_from_ri_ep(b60_df), do_boot=False)

    joint_all = pd.DataFrame([
        {"spec": "primary_harmonized_full", **j_full},
        {"spec": "matched_observed_term_only", **j_matched},
        {"spec": "conv_history_adjusted", **j_conv},
        {"spec": "bridge_30s", **j_b30},
        {"spec": "bridge_60s", **j_b60},
    ])
    joint_all.to_csv(OUT_DIR / "joint_transition_contrasts.csv", index=False)
    print("\n=== JOINT TRANSITION CONTRASTS (H1B & H1W) ===")
    print(joint_all[["spec", "n_rows", "diff_B_T_minus_R", "p_diff_B", "diff_W_T_minus_R", "p_diff_W"]].to_string(index=False))

    bal_df = joint_all[["spec", "bal_B", "se_bal_B", "p_bal_B", "act_B", "se_act_B", "p_act_B", "bal_W", "se_bal_W", "p_bal_W", "act_W", "se_act_W", "p_act_W"]].copy()
    bal_df.to_csv(OUT_DIR / "transition_balance_activity_results.csv", index=False)
    print("\n=== EXP 4: BALANCE VS ACTIVITY ===")
    print(bal_df[["spec", "bal_B", "p_bal_B", "act_B", "p_act_B", "bal_W", "p_bal_W", "act_W", "p_act_W"]].to_string(index=False))


if __name__ == "__main__":
    main()
