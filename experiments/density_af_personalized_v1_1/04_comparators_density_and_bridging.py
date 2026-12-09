#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF V1.1 Part 4 & 5: Strong comparators, calibration, observed-density subset, and Bayesian bridging."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
P_DIR = REPO_ROOT / "experiments" / "density_af_personalized"
V1_1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "af_density_termination"))
from importlib import import_module
gf_mod = import_module("01_hierarchical_gamma_frailty")
p1_mod = import_module("01_isolate_bayesian_adaptation")
from density_fast import exact_density  # noqa: E402

SEED = 2027
N_BOOT = 1000
TOL = 1e-6


def paired_macro_boot(
    df: pd.DataFrame,
    p_new: np.ndarray,
    p_base: np.ndarray,
    y1h: np.ndarray,
    w1h: np.ndarray,
    weighting: str,
    subset_mask: np.ndarray | None = None,
) -> dict:
    cohorts = sorted(df["cohort"].unique().tolist())
    rng = np.random.default_rng(SEED)
    base_m = np.ones(len(df), dtype=bool) if subset_mask is None else subset_mask
    pts_by_coh = {c: df.loc[(df["cohort"] == c) & base_m, "patient"].unique() for c in cohorts}
    pt_to_idx = {p: np.where((df["patient"].to_numpy() == p) & base_m & (w1h > 0))[0] for p in df.loc[base_m, "patient"].unique()}

    da_c, db_c, obs_da, obs_db = {}, {}, [], []
    for c in cohorts:
        mc = (df["cohort"].to_numpy() == c) & base_m & (w1h > 0)
        if mc.sum() < 15 or len(np.unique(y1h[mc])) < 2:
            continue
        if weighting == "patient_weighted":
            sub_pts = df.loc[mc, "patient"]
            bw = 1.0 / sub_pts.map(sub_pts.value_counts()).to_numpy(float)
        else:
            bw = np.ones(int(mc.sum()))
        wt = w1h[mc] * bw
        obs_da.append(float(roc_auc_score(y1h[mc], p_new[mc], sample_weight=wt) - roc_auc_score(y1h[mc], p_base[mc], sample_weight=wt)))
        obs_db.append(float(np.average((y1h[mc] - p_new[mc]) ** 2, weights=wt) - np.average((y1h[mc] - p_base[mc]) ** 2, weights=wt)))

        da_l, db_l = [], []
        c_pts = pts_by_coh[c]
        for _ in range(N_BOOT):
            sp = rng.choice(c_pts, size=len(c_pts), replace=True)
            idx = np.concatenate([pt_to_idx[p] for p in sp])
            if len(np.unique(y1h[idx])) < 2:
                continue
            wb_i = np.ones(len(idx)) if weighting == "episode_weighted" else np.concatenate([np.full(len(pt_to_idx[p]), 1.0 / max(len(pt_to_idx[p]), 1)) for p in sp])
            wt_i = w1h[idx] * wb_i
            da_l.append(roc_auc_score(y1h[idx], p_new[idx], sample_weight=wt_i) - roc_auc_score(y1h[idx], p_base[idx], sample_weight=wt_i))
            db_l.append(np.average((y1h[idx] - p_new[idx]) ** 2, weights=wt_i) - np.average((y1h[idx] - p_base[idx]) ** 2, weights=wt_i))
        da_c[c], db_c[c] = da_l, db_l

    valid_cohs = list(da_c.keys())
    nm = min(len(da_c[c]) for c in valid_cohs)
    mda = np.mean([da_c[c][:nm] for c in valid_cohs], axis=0)
    mdb = np.mean([db_c[c][:nm] for c in valid_cohs], axis=0)
    return dict(
        delta_auroc=float(np.mean(obs_da)), delta_auroc_ci_low=float(np.percentile(mda, 2.5)), delta_auroc_ci_high=float(np.percentile(mda, 97.5)),
        delta_brier=float(np.mean(obs_db)), delta_brier_ci_low=float(np.percentile(mdb, 2.5)), delta_brier_ci_high=float(np.percentile(mdb, 97.5)),
    )


def run_bayesian_bridging(bridge_sec: float) -> list[dict]:
    """Run BayesianGammaFrailty Arms D_Pop, F, G, H, I under 30s or 60s episode bridging."""
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    unk_rec = {k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)) for k, g in rhythms.groupby(["cohort", "record"])}
    runs_all = []
    for (coh, rec), g in rhythms.groupby(["cohort", "record"]):
        g = g.sort_values("start_sec").reset_index(drop=True)
        pt = f"{coh}:{g['patient'].iloc[0]}"
        cur_s = cur_e = None
        i = 0
        while i < len(g):
            r = g.iloc[i]
            if r["rhythm"] == "AF":
                if cur_s is None:
                    cur_s, cur_e = float(r["start_sec"]), float(r["end_sec"])
                    cs = (i == 0) or (g.iloc[i - 1]["rhythm"] == "unknown")
                else:
                    cur_e = float(r["end_sec"])
                if i + 2 < len(g):
                    nxt, nxt2 = g.iloc[i + 1], g.iloc[i + 2]
                    if nxt["rhythm"] == "nonAF" and float(nxt["dur_sec"]) <= bridge_sec + TOL and nxt2["rhythm"] == "AF":
                        i += 2
                        cur_e = float(nxt2["end_sec"])
                        continue
                ce = (i == len(g) - 1) or (g.iloc[i + 1]["rhythm"] == "unknown")
                runs_all.append(dict(cohort=coh, record=rec, patient=pt, onset_sec=cur_s, offset_sec=cur_e, dur_sec=cur_e - cur_s, cs=cs, ce=ce))
                cur_s = cur_e = None
            i += 1
    rdf = pd.DataFrame(runs_all)
    runs_rec = {k: list(zip(g["onset_sec"], g["offset_sec"])) for k, g in rdf.groupby(["cohort", "record"])}

    rows = []
    for r in rdf.itertuples(index=False):
        if r.cs or r.dur_sec <= 360.0 or r.onset_sec < 21600.0 - TOL:
            continue
        unk = unk_rec.get((r.cohort, r.record), [])
        w0, w1 = r.onset_sec - 21600.0, r.onset_sec
        if sum(max(0.0, min(w1, b) - max(w0, a)) for a, b in unk) > TOL:
            continue
        clips = [(max(w0, a), min(w1, b)) for a, b in runs_rec[(r.cohort, r.record)] if a < w1 and b > w0]
        af = sum(b - a for a, b in clips)
        is_zero = af <= TOL
        dens = float(np.clip(exact_density(clips, 21600.0), 0.0, 1.0)) if (TOL < af < 21600.0 - TOL) else 0.0
        gaps = [b[0] - a[1] for a, b in zip(clips, clips[1:])]
        times = [b - a for a, b in clips]
        recency = (w1 - clips[-1][1]) if clips else 21600.0
        last_dur = (clips[-1][1] - clips[-1][0]) if clips else 0.0
        rows.append(dict(
            cohort=r.cohort, record=r.record, patient=r.patient,
            onset_sec=r.onset_sec, offset_sec=r.offset_sec,
            remaining_sec=r.dur_sec - 360.0, terminated=not r.ce,
            w6h_burden=af / 21600.0, w6h_zero=float(is_zero), w6h_density_fill=dens,
            w6h_log_runs=np.log1p(len(clips)), w6h_log_recency=np.log1p(recency),
            w6h_longest_share_fill=(max(times) / af) if af > TOL else 0.0,
            log_exact_last_dur=np.log1p(last_dur), has_prior_af=float(len(clips) > 0),
        ))
    bdf = pd.DataFrame(rows).sort_values(["patient", "onset_sec"]).reset_index(drop=True)
    # Strictly past-only mean density
    bdf["hist_dens"] = bdf.groupby("patient")["w6h_density_fill"].transform(lambda s: s.expanding().mean().shift(1))
    bdf["rel_density"] = bdf["w6h_density_fill"] - bdf["hist_dens"].fillna(bdf["w6h_density_fill"])
    bdf["has_prior_dens"] = bdf["hist_dens"].notna().astype(float)

    y_b, w_b = p1_mod.compute_ipcw(bdf, 3600.0)
    cohorts = sorted(bdf["cohort"].unique().tolist())
    conv = ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]
    arms_b = {
        "ArmD_OrdinaryPE": (conv, "ordinary"),
        "ArmF_BayesFrailty": (conv, "posterior"),
        "ArmG_BayesFrailty_AbsDensity": (conv + ["w6h_density_fill"], "posterior"),
        "ArmH_BayesFrailty_RelDensity": (conv + ["rel_density", "has_prior_dens"], "posterior"),
        "ArmI_BayesFrailty_AbsAndRel": (conv + ["w6h_density_fill", "rel_density", "has_prior_dens"], "posterior"),
    }
    out = []
    for arm_name, (cols, mode) in arms_b.items():
        p_oof = np.zeros(len(bdf))
        for c in cohorts:
            tr_idx, te_idx = np.where(bdf["cohort"] != c)[0], np.where(bdf["cohort"] == c)[0]
            sc = StandardScaler()
            Xtr = sc.fit_transform(bdf[cols].iloc[tr_idx])
            Xte = sc.transform(bdf[cols].iloc[te_idx])
            Xall = np.zeros((len(bdf), len(cols)))
            Xall[tr_idx], Xall[te_idx] = Xtr, Xte
            d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(bdf["remaining_sec"].iloc[tr_idx].to_numpy(float), bdf["terminated"].iloc[tr_idx].to_numpy(int))
            ev_tr = bdf["terminated"].iloc[tr_idx].to_numpy(float)
            if mode == "ordinary":
                g_o, b_o = p1_mod.fit_ordinary_pe(d_tr, lb_tr, ev_tr, Xtr)
                S_te = gf_mod.predict_pareto_survival(Xte, g_o, b_o, 1e6, np.zeros(len(te_idx)), np.zeros(len(te_idx)))
            else:
                _, pt_c = np.unique(bdf["patient"].iloc[tr_idx].to_numpy(), return_inverse=True)
                g_h, b_h, a_h = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, Xtr, pt_c, int(pt_c.max() + 1))
                N_pr, Lam_pr, _ = gf_mod.compute_strictly_past_frailty(bdf, Xall, g_h, b_h, a_h)
                S_te = gf_mod.predict_pareto_survival(Xte, g_h, b_h, a_h, N_pr[te_idx], Lam_pr[te_idx])
            p_oof[te_idx] = 1.0 - S_te[:, 3]
        aucs = [roc_auc_score(y_b[(bdf["cohort"] == c) & (w_b > 0)], p_oof[(bdf["cohort"] == c) & (w_b > 0)], sample_weight=w_b[(bdf["cohort"] == c) & (w_b > 0)]) for c in cohorts]
        brs = [np.average((y_b[(bdf["cohort"] == c) & (w_b > 0)] - p_oof[(bdf["cohort"] == c) & (w_b > 0)]) ** 2, weights=w_b[(bdf["cohort"] == c) & (w_b > 0)]) for c in cohorts]
        out.append(dict(bridging=f"bridge_{int(bridge_sec)}s", arm=arm_name, n_episodes=len(bdf), n_patients=int(bdf["patient"].nunique()), macro_auroc=float(np.mean(aucs)), macro_brier=float(np.mean(brs))))
    return out


def main() -> None:
    df = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    p_bayes = pd.read_parquet(P_DIR / "patient_adaptation_predictions.parquet")
    p_ml = pd.read_parquet(P_DIR / "persist_oof_partA.parquet")
    p_pfn = pd.read_parquet(P_DIR / "persist_oof_survivalpfn.parquet")
    p_gru = pd.read_parquet(P_DIR / "persist_oof_gru.parquet")
    preds = pd.concat([p_bayes, p_ml, p_pfn, p_gru], ignore_index=True)

    y1h, w1h = p1_mod.compute_ipcw(df, 3600.0)

    def get_p(mod: str, arm: str) -> np.ndarray:
        g = preds[(preds["split_type"] == "leave_one_cohort_out") & (preds["model"] == mod) & (preds["arm"] == arm)].sort_values("row_idx")
        return np.clip(g["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)

    p_bf = get_p("BayesianGammaFrailty", "ArmF_ConvHistory_BayesFrailty")
    p_bg = get_p("BayesianGammaFrailty", "ArmG_BayesFrailty_AbsDensity")
    p_bh = get_p("BayesianGammaFrailty", "ArmH_BayesFrailty_RelDensity")
    p_bi = get_p("BayesianGammaFrailty", "ArmI_BayesFrailty_AbsAndRelDensity")

    # 1. Strong-comparator contrasts (LOCO Macro, conditional fixed-prediction bootstrap)
    comp_rows = []
    for w_type in ["episode_weighted", "patient_weighted"]:
        for lbl, p_cmp in [
            ("BayesFrailty_F_vs_DiscreteLogit_D", get_p("DiscreteLogit", "ArmD_ConvHistory")),
            ("BayesFrailty_F_vs_LightGBM_D", get_p("LightGBM", "ArmD_ConvHistory")),
            ("BayesFrailty_F_vs_SurvivalPFN_D", get_p("SurvivalPFN", "ArmD_ConvHistory")),
            ("BayesFrailty_F_vs_CompactGRU_F", get_p("CompactGRU", "ArmF_Personalized")),
        ]:
            res = paired_macro_boot(df, p_bf, p_cmp, y1h, w1h, w_type)
            comp_rows.append(dict(category="strong_comparator", weighting=w_type, contrast=lbl, **res))

        # 2. Density contrasts (Full 618 vs Observed Prior Defined-Density n=404)
        obs_dens_mask = (df["n_prior_defined_dens"] >= 1).to_numpy(bool)
        for sub_lbl, m_sub in [("ALL_618_ep", None), ("OBS_PRIOR_DENS_404_ep", obs_dens_mask)]:
            for cname, pn, pb in [
                ("BayesFrailty_G_vs_F", p_bg, p_bf),
                ("BayesFrailty_H_vs_F", p_bh, p_bf),
                ("BayesFrailty_I_vs_F", p_bi, p_bf),
                ("BayesFrailty_I_vs_G", p_bi, p_bg),
                ("SurvivalPFN_I_vs_G", get_p("SurvivalPFN", "ArmI_Personalized_AbsAndRelDensity"), get_p("SurvivalPFN", "ArmG_Personalized_AbsDensity")),
            ]:
                res = paired_macro_boot(df, pn, pb, y1h, w1h, w_type, m_sub)
                comp_rows.append(dict(category=f"density_{sub_lbl}", weighting=w_type, contrast=cname, **res))

    pd.DataFrame(comp_rows).to_csv(V1_1_DIR / "strong_comparator_and_density_contrasts.csv", index=False)

    # 3. Calibration Plot by Cohort (BayesianGammaFrailty ArmF vs LightGBM ArmD)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    for ax, coh in zip(axes, ["IRIDIA", "SHDB", "LTAFDB"]):
        cm = (df["cohort"].to_numpy() == coh) & (w1h > 0)
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Ideal")
        for lbl, p_arr, col, mk in [
            ("BayesGammaFrailty (F)", p_bf, "#2b6cb0", "o"),
            ("LightGBM (D)", get_p("LightGBM", "ArmD_ConvHistory"), "#2f855a", "^"),
        ]:
            qs = np.quantile(p_arr[cm], np.linspace(0, 1, 6))
            xs, ys = [], []
            for q0, q1 in zip(qs[:-1], qs[1:]):
                bm = cm & (p_arr >= q0) & (p_arr <= q1 + 1e-9)
                if bm.sum() >= 5:
                    xs.append(float(np.average(p_arr[bm], weights=w1h[bm])))
                    ys.append(float(np.average(y1h[bm], weights=w1h[bm])))
            ax.plot(xs, ys, marker=mk, color=col, lw=1.8, ms=6, label=lbl)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted 1-h Termination Prob.")
        ax.set_ylabel("Observed IPCW Termination Prob.")
        ax.set_title(f"{coh} Calibration")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax.grid(True, alpha=0.25, ls="--")
    fig.savefig(V1_1_DIR / "fig_v1_1_calibration.png", dpi=250)
    plt.close(fig)

    # 4. Bayesian Bridging Sensitivity (30s & 60s)
    br_df = pd.DataFrame(run_bayesian_bridging(30.0) + run_bayesian_bridging(60.0))
    br_df.to_csv(V1_1_DIR / "bayesian_bridging_sensitivity.csv", index=False)

    print("=== V1.1 Part 4 & 5: Strong Comparators & Density Contrasts (Episode-Weighted LOCO Macro) ===")
    cdf = pd.DataFrame(comp_rows)
    print(cdf[cdf["weighting"] == "episode_weighted"][["category", "contrast", "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier", "delta_brier_ci_low", "delta_brier_ci_high"]].to_string(index=False))
    print("\n=== BayesianGammaFrailty Bridging Sensitivity (30s & 60s) ===")
    print(br_df.to_string(index=False))


if __name__ == "__main__":
    main()
