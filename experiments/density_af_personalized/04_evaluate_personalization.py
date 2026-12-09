#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF Experiment 5: Comprehensive evaluation, bootstrap contrasts, learning curves, LTAFDB-out, & bridging."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
TOL = 1e-6

sys.path.insert(0, str(REPO_ROOT / "experiments" / "af_density_termination"))
from density_fast import exact_density  # noqa: E402


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    pos = w > 0
    if pos.any():
        w[pos] *= pos.sum() / w[pos].sum()
    return y, w


def cal_int_slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    lp = np.log(pc / (1.0 - pc))
    try:
        lr = LogisticRegression(C=1e4, max_iter=500).fit(lp[:, None], y.astype(int), sample_weight=w)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def score_mask(df: pd.DataFrame, p1h: np.ndarray, y1h: np.ndarray, w1h: np.ndarray, mask: np.ndarray, weighting: str) -> dict:
    if weighting == "patient_weighted":
        sub_pts = df.loc[mask, "patient"]
        bw = np.zeros(len(df))
        bw[mask] = 1.0 / sub_pts.map(sub_pts.value_counts()).to_numpy(float)
    else:
        bw = np.ones(len(df))
    m = mask & ((w1h * bw) > 0)
    wt = (w1h * bw)[m]
    if len(np.unique(y1h[m])) < 2 or m.sum() < 10:
        return dict(n_episodes=int(mask.sum()), n_patients=int(df.loc[mask, "patient"].nunique()), auroc_1h=np.nan, ipcw_brier_1h=np.nan, cal_intercept=np.nan, cal_slope=np.nan)
    auc = float(roc_auc_score(y1h[m], p1h[m], sample_weight=wt))
    br = float(np.average((y1h[m] - p1h[m]) ** 2, weights=wt))
    ci, cs = cal_int_slope(y1h[m], p1h[m], wt)
    return dict(n_episodes=int(mask.sum()), n_patients=int(df.loc[mask, "patient"].nunique()), auroc_1h=auc, ipcw_brier_1h=br, cal_intercept=ci, cal_slope=cs)


def run_bridging_sensitivity(bridge_sec: float) -> list[dict]:
    """Quick DiscreteLogit LOCO check on 30s and 60s bridged runs for Arms D, F, I."""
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
        dens = float(np.clip(exact_density(clips, 21600.0), 0.0, 1.0)) if (TOL < af < 21600.0 - TOL) else 0.0
        # Past-only prior count & mean density
        rec_eps = rdf[(rdf["cohort"] == r.cohort) & (rdf["record"] == r.record) & (rdf["offset_sec"] <= r.onset_sec + TOL)]
        rows.append(dict(
            cohort=r.cohort, patient=r.patient, remaining_sec=r.dur_sec - 360.0, terminated=not r.ce,
            event_60m=(not r.ce) and (r.dur_sec - 360.0 <= 3600.0),
            burden=af / 21600.0, density=dens, n_prior=len(rec_eps),
            prior_mean_af=float(rec_eps["dur_sec"].mean()) if len(rec_eps) else 0.0,
        ))
    bdf = pd.DataFrame(rows).reset_index(drop=True)
    y_b, w_b = compute_ipcw(bdf, 3600.0)
    bdf["rel_dens_p"] = bdf["density"] - bdf.groupby("patient")["density"].transform(lambda s: s.expanding().mean().shift(1)).fillna(bdf["density"])
    arms_b = {
        "ArmD_ConvHistory": ["burden", "n_prior"],
        "ArmF_Personalized": ["burden", "n_prior", "prior_mean_af"],
        "ArmI_Personalized_AbsAndRelDensity": ["burden", "n_prior", "prior_mean_af", "density", "rel_dens_p"],
    }
    cohorts = sorted(bdf["cohort"].unique().tolist())
    out = []
    for a_name, cols in arms_b.items():
        p_oof = np.zeros(len(bdf))
        for c in cohorts:
            tr, te = bdf["cohort"] != c, bdf["cohort"] == c
            sc = StandardScaler()
            Xtr = sc.fit_transform(bdf.loc[tr, cols])
            Xte = sc.transform(bdf.loc[te, cols])
            clf = LogisticRegression(C=1.0).fit(Xtr, bdf.loc[tr, "event_60m"].astype(int))
            p_oof[te] = clf.predict_proba(Xte)[:, 1]
        aucs = [roc_auc_score(y_b[(bdf["cohort"] == c) & (w_b > 0)], p_oof[(bdf["cohort"] == c) & (w_b > 0)], sample_weight=w_b[(bdf["cohort"] == c) & (w_b > 0)]) for c in cohorts]
        brs = [np.average((y_b[(bdf["cohort"] == c) & (w_b > 0)] - p_oof[(bdf["cohort"] == c) & (w_b > 0)]) ** 2, weights=w_b[(bdf["cohort"] == c) & (w_b > 0)]) for c in cohorts]
        out.append(dict(sensitivity=f"bridge_{int(bridge_sec)}s", arm=a_name, n_episodes=len(bdf), n_patients=int(bdf["patient"].nunique()), macro_auroc=float(np.mean(aucs)), macro_brier=float(np.mean(brs))))
    return out


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    p_bayes = pd.read_parquet(OUT_DIR / "patient_adaptation_predictions.parquet")
    p_ml = pd.read_parquet(OUT_DIR / "persist_oof_partA.parquet")
    p_pfn = pd.read_parquet(OUT_DIR / "persist_oof_survivalpfn.parquet")
    p_gru = pd.read_parquet(OUT_DIR / "persist_oof_gru.parquet")
    preds = pd.concat([p_bayes, p_ml, p_pfn, p_gru], ignore_index=True)

    y1h, w1h = compute_ipcw(df, 3600.0)
    cohorts = ["IRIDIA", "SHDB", "LTAFDB"]

    # 1. Personalized Survival Ablation & Cohort-Specific Results
    ab_rows = []
    coh_rows = []
    for (split_type, arm, model), g in preds.groupby(["split_type", "arm", "model"]):
        sub = g.sort_values("row_idx").reset_index(drop=True)
        p1h = np.clip(sub["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)
        for weighting in ["episode_weighted", "patient_weighted"]:
            c_res = {}
            for coh in cohorts:
                cm = (df["cohort"].to_numpy() == coh)
                sc = score_mask(df, p1h, y1h, w1h, cm, weighting)
                c_res[coh] = sc
                coh_rows.append(dict(split_type=split_type, arm=arm, model=model, weighting=weighting, cohort=coh, **sc))

            # Macro 3-cohort mean & Leave-One-LTAFDB-Out (IRIDIA + SHDB macro)
            ab_rows.append(dict(
                split_type=split_type, arm=arm, model=model, weighting=weighting, scope="MACRO_3COHORT_MEAN",
                n_episodes=int(sum(c_res[c]["n_episodes"] for c in cohorts)),
                n_patients=int(sum(c_res[c]["n_patients"] for c in cohorts)),
                auroc_1h=float(np.nanmean([c_res[c]["auroc_1h"] for c in cohorts])),
                ipcw_brier_1h=float(np.nanmean([c_res[c]["ipcw_brier_1h"] for c in cohorts])),
                cal_intercept=float(np.nanmean([c_res[c]["cal_intercept"] for c in cohorts])),
                cal_slope=float(np.nanmean([c_res[c]["cal_slope"] for c in cohorts])),
            ))
            ab_rows.append(dict(
                split_type=split_type, arm=arm, model=model, weighting=weighting, scope="EXCL_LTAFDB_MACRO_IRIDIA_SHDB",
                n_episodes=int(c_res["IRIDIA"]["n_episodes"] + c_res["SHDB"]["n_episodes"]),
                n_patients=int(c_res["IRIDIA"]["n_patients"] + c_res["SHDB"]["n_patients"]),
                auroc_1h=float(np.nanmean([c_res["IRIDIA"]["auroc_1h"], c_res["SHDB"]["auroc_1h"]])),
                ipcw_brier_1h=float(np.nanmean([c_res["IRIDIA"]["ipcw_brier_1h"], c_res["SHDB"]["ipcw_brier_1h"]])),
                cal_intercept=float(np.nanmean([c_res["IRIDIA"]["cal_intercept"], c_res["SHDB"]["cal_intercept"]])),
                cal_slope=float(np.nanmean([c_res["IRIDIA"]["cal_slope"], c_res["SHDB"]["cal_slope"]])),
            ))

    pd.DataFrame(ab_rows).to_csv(OUT_DIR / "personalized_survival_ablation.csv", index=False)

    # Add bridging sensitivity to cohort_specific_personalization_results.csv
    br_rows = run_bridging_sensitivity(30.0) + run_bridging_sensitivity(60.0)
    pd.concat([pd.DataFrame(coh_rows), pd.DataFrame(br_rows)], ignore_index=True).to_csv(OUT_DIR / "cohort_specific_personalization_results.csv", index=False)

    # 2. Density & Personalization Incremental Contrasts (1,000 paired patient-bootstraps)
    contrasts = [
        ("F_vs_D_Personalization_Beyond_ConvHist", "ArmF_Personalized", "ArmD_ConvHistory"),
        ("G_vs_F_AbsDensity_Beyond_Personalized", "ArmG_Personalized_AbsDensity", "ArmF_Personalized"),
        ("H_vs_F_RelDensity_Beyond_Personalized", "ArmH_Personalized_RelDensity", "ArmF_Personalized"),
        ("I_vs_G_Contextual_Beyond_AbsAndPers", "ArmI_Personalized_AbsAndRelDensity", "ArmG_Personalized_AbsDensity"),
        ("F_vs_D_BayesFrailty_Beyond_Pop", "ArmF_ConvHistory_BayesFrailty", "ArmD_ConvHistory_Pop"),
        ("G_vs_F_BayesFrailty_AbsDensity", "ArmG_BayesFrailty_AbsDensity", "ArmF_ConvHistory_BayesFrailty"),
        ("H_vs_F_BayesFrailty_RelDensity", "ArmH_BayesFrailty_RelDensity", "ArmF_ConvHistory_BayesFrailty"),
        ("I_vs_G_BayesFrailty_Contextual", "ArmI_BayesFrailty_AbsAndRelDensity", "ArmG_BayesFrailty_AbsDensity"),
    ]
    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in cohorts}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}

    inc_rows = []
    for split_type in ["patient_5fold_cv", "leave_one_cohort_out"]:
        for model in ["BayesianGammaFrailty", "DiscreteLogit", "LightGBM", "SurvivalPFN"]:
            for cname, a_new, a_base in contrasts:
                gn = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == a_new)].sort_values("row_idx")
                gb = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == a_base)].sort_values("row_idx")
                if len(gn) == 0 or len(gb) == 0:
                    continue
                pn, pb = gn["p_term_1h"].to_numpy(float), gb["p_term_1h"].to_numpy(float)
                da_c, db_c, obs_da, obs_db = {}, {}, [], []
                for c in cohorts:
                    mc = (df["cohort"].to_numpy() == c) & (w1h > 0)
                    obs_da.append(float(roc_auc_score(y1h[mc], pn[mc], sample_weight=w1h[mc]) - roc_auc_score(y1h[mc], pb[mc], sample_weight=w1h[mc])))
                    obs_db.append(float(np.average((y1h[mc] - pn[mc]) ** 2, weights=w1h[mc]) - np.average((y1h[mc] - pb[mc]) ** 2, weights=w1h[mc])))
                    da_l, db_l = [], []
                    for _ in range(N_BOOT):
                        sp = rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True)
                        idx = np.concatenate([pt_to_idx[p] for p in sp])
                        idx = idx[w1h[idx] > 0]
                        if len(np.unique(y1h[idx])) < 2:
                            continue
                        da_l.append(roc_auc_score(y1h[idx], pn[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], pb[idx], sample_weight=w1h[idx]))
                        db_l.append(np.average((y1h[idx] - pn[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - pb[idx]) ** 2, weights=w1h[idx]))
                    da_c[c], db_c[c] = da_l, db_l
                nm = min(len(da_c[c]) for c in cohorts)
                mda = np.mean([da_c[c][:nm] for c in cohorts], axis=0)
                mdb = np.mean([db_c[c][:nm] for c in cohorts], axis=0)
                inc_rows.append(dict(
                    split_type=split_type, model=model, contrast=cname, scope="MACRO_3COHORT_MEAN",
                    delta_auroc=float(np.mean(obs_da)),
                    delta_auroc_ci_low=float(np.percentile(mda, 2.5)), delta_auroc_ci_high=float(np.percentile(mda, 97.5)),
                    delta_brier=float(np.mean(obs_db)),
                    delta_brier_ci_low=float(np.percentile(mdb, 2.5)), delta_brier_ci_high=float(np.percentile(mdb, 97.5)),
                ))
    pd.DataFrame(inc_rows).to_csv(OUT_DIR / "density_contextual_incremental_value.csv", index=False)

    # 3. Sequential Adaptation Learning Curves (Identical target episodes within each prior-count stratum!)
    lc_rows = []
    strata_defs = [
        ("0_cold_start", df["n_prior_complete_ep"] == 0),
        ("1_plus_prior", df["n_prior_complete_ep"] >= 1),
        ("2_plus_prior", df["n_prior_complete_ep"] >= 2),
        ("3_plus_prior", df["n_prior_complete_ep"] >= 3),
        ("5_plus_prior", df["n_prior_complete_ep"] >= 5),
    ]
    eval_pairs = [
        ("BayesianGammaFrailty", "ArmD_ConvHistory_Pop"),
        ("BayesianGammaFrailty", "ArmF_ConvHistory_BayesFrailty"),
        ("BayesianGammaFrailty", "ArmI_BayesFrailty_AbsAndRelDensity"),
        ("DiscreteLogit", "ArmD_ConvHistory"),
        ("DiscreteLogit", "ArmF_Personalized"),
        ("DiscreteLogit", "ArmI_Personalized_AbsAndRelDensity"),
        ("LightGBM", "ArmD_ConvHistory"),
        ("LightGBM", "ArmF_Personalized"),
        ("LightGBM", "ArmI_Personalized_AbsAndRelDensity"),
        ("SurvivalPFN", "ArmD_ConvHistory"),
        ("SurvivalPFN", "ArmF_Personalized"),
        ("SurvivalPFN", "ArmI_Personalized_AbsAndRelDensity"),
    ]
    for st_name, st_mask in strata_defs:
        m_arr = st_mask.to_numpy(bool) & (w1h > 0)
        for mod, arm in eval_pairs:
            g = preds[(preds["split_type"] == "leave_one_cohort_out") & (preds["model"] == mod) & (preds["arm"] == arm)].sort_values("row_idx")
            p1h = np.clip(g["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)
            auc = float(roc_auc_score(y1h[m_arr], p1h[m_arr], sample_weight=w1h[m_arr])) if len(np.unique(y1h[m_arr])) > 1 else np.nan
            br = float(np.average((y1h[m_arr] - p1h[m_arr]) ** 2, weights=w1h[m_arr]))
            lc_rows.append(dict(
                prior_stratum=st_name, split_type="leave_one_cohort_out", model=mod, arm=arm,
                n_episodes=int(st_mask.sum()), n_patients=int(df.loc[st_mask, "patient"].nunique()),
                pooled_stratum_auroc=auc, pooled_stratum_ipcw_brier=br,
            ))
    pd.DataFrame(lc_rows).to_csv(OUT_DIR / "adaptation_learning_curves.csv", index=False)

    print("=== PERSIST-AF Experiment 5: Summary ===")
    ab_show = pd.DataFrame(ab_rows)
    print("\n[LOCO Macro 3-Cohort Mean (Episode-Weighted)]")
    print(ab_show[(ab_show["split_type"] == "leave_one_cohort_out") & (ab_show["weighting"] == "episode_weighted") & (ab_show["scope"] == "MACRO_3COHORT_MEAN")][["model", "arm", "auroc_1h", "ipcw_brier_1h", "cal_slope"]].to_string(index=False))
    print("\n[LOCO Macro Contrasts (1,000 Patient Bootstraps)]")
    inc_df = pd.DataFrame(inc_rows)
    print(inc_df[inc_df["split_type"] == "leave_one_cohort_out"][["model", "contrast", "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier", "delta_brier_ci_low", "delta_brier_ci_high"]].to_string(index=False))
    print("\n[Bridging Sensitivity (DiscreteLogit LOCO Macro)]")
    print(pd.DataFrame(br_rows).to_string(index=False))


if __name__ == "__main__":
    main()
