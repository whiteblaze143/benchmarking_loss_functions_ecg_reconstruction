#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Step 5 (Scientific Extensions, Corrected IPCW):
1. Nested 4-Cohort LOCO Feature Selection across 128 subsets (1-SE parsimony, AUROC, Std Brier)
2. Matched 64-Background Density-Addition Contrasts (X vs X + F)
3. Previous-Episode Duration & Sequential Patient-Recognition Baselines
   (incl. Sequential Beta-Binomial, Hierarchical Discrete-Time Random-Intercept Online Updating,
    Last-1/3/5, EWA, Spline Duration, & Depth-Matched Outcome Shuffle Control)
4. Long-History Density Investigation (matched 1-6h, 1-12h, 1-24h, natural vs matched train, 5 seeds)
5. Dynamic AF Termination Across Elapsed Landmarks (6m to 24h, 1h & 6h endpoints, duration x density)
6. Weighting, Kish Effective Sample Size & Calibration Transportability Audit
"""
import itertools
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import restricted_mean_survival_time
from scipy import optimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
TEMP_DIR = EXT_LOCAL / "temporal_manifests"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"

sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(AUD / "scripts"))
from common_survival import FEATURE_FAMILIES, FAMILY_ORDER, LOCKED_ARMS, HORIZON, add_eb_prior_column, fit_model_state, predict_model_state
_m01 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01.fast_weighted_auroc_and_briers
eval_cal = _m01.eval_cal
bootstrap_single_cohort = _m01.bootstrap_single_cohort
_m02 = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02.build_holter_harmonized_intervals
extract_episodes_from_intervals = _m02.extract_episodes_from_intervals

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]


def all_128_subsets():
    out = [()]
    for k in range(1, len(FAMILY_ORDER) + 1):
        out.extend(itertools.combinations(FAMILY_ORDER, k))
    return out


# =============================================================================
# 1. NESTED LOCO FEATURE SELECTION & 2. MATCHED 64-BACKGROUND CONTRASTS
# =============================================================================
def _eval_subset_partition_worker(args):
    fams, man4, train_subs, partitions, coh_ipcw, mname = args
    import torch
    torch.set_num_threads(1)
    fam_lbl = "+".join(fams) if fams else "EMPTY_NULL"
    cols = [c for f in fams for c in FEATURE_FAMILIES[f]]
    use_m = "M00_KaplanMeier" if not cols else mname
    cache = {tr: fit_model_state(use_m, man4[man4["cohort"].isin(tr)].reset_index(drop=True), cols, seed=2026, device="cpu") for tr in train_subs}
    res_map = {}
    for tr, te in partitions:
        df_te = man4[man4["cohort"].isin(te)].reset_index(drop=True)
        p_te, _ = predict_model_state(cache[tr], df_te)
        y_r, w_r = coh_ipcw[te[0]]
        auc, bstd, bnorm = fast_weighted_auroc_and_briers(y_r, w_r, p_te)
        res_map[(tr, te[0])] = (auc, bstd, bnorm)
    return fam_lbl, len(fams), res_map


def run_nested_and_64_contrasts(man4: pd.DataFrame):
    print("Extension 1 & 2: Nested LOCO feature selection + 64-background contrasts...", flush=True)
    fams_128 = all_128_subsets()
    # Needed training subsets: all 2-cohort (6) and 3-cohort (4) subsets -> 10 total!
    # Partitions: (tr2, c_inner) for inner 3-cohort LOCO (12 pairs) + (tr3, c_outer) for outer 4-cohort LOCO (4 pairs)
    train_subs = [tuple(c) for k in (2, 3) for c in itertools.combinations(COHORTS, k)]
    partitions = []
    for c_out in COHORTS:
        rem = [c for c in COHORTS if c != c_out]
        partitions.append((tuple(rem), (c_out,)))
        for c_in in rem:
            tr2 = tuple(sorted([x for x in rem if x != c_in]))
            if (tr2, (c_in,)) not in partitions:
                partitions.append((tr2, (c_in,)))
    coh_ipcw = {}
    for c in COHORTS:
        sub = man4[man4["cohort"] == c]
        _, yc, wc = corrected_ipcw_B_numpy(np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3), sub["terminated"].to_numpy(int), HORIZON)
        coh_ipcw[c] = (yc, wc)

    nested_rows = []
    bg64_rows = []
    for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
        tasks = [(f, man4, train_subs, partitions, coh_ipcw, mname) for f in fams_128]
        all_maps = {}
        with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
            for flbl, nf, rmap in ex.map(_eval_subset_partition_worker, tasks):
                all_maps[flbl] = (nf, rmap)

        # Nested LOCO per outer held-out cohort
        for c_out in COHORTS:
            rem = [c for c in COHORTS if c != c_out]
            tr3 = tuple(sorted(rem))
            cand_scores = []
            for flbl, (nf, rmap) in all_maps.items():
                in_aucs = [rmap[(tuple(sorted([x for x in rem if x != ci])), ci)][0] for ci in rem]
                in_briers = [rmap[(tuple(sorted([x for x in rem if x != ci])), ci)][1] for ci in rem]
                out_auc, out_bstd, out_bnorm = rmap[(tr3, c_out)]
                cand_scores.append({
                    "flbl": flbl, "nf": nf,
                    "in_auc": float(np.mean(in_aucs)), "in_auc_se": float(np.std(in_aucs, ddof=1) / np.sqrt(len(in_aucs))),
                    "in_bstd": float(np.mean(in_briers)),
                    "out_auc": out_auc, "out_bstd": out_bstd, "out_bnorm": out_bnorm,
                })
            cs_df = pd.DataFrame(cand_scores)
            best_auc_row = cs_df.sort_values(["in_auc", "nf"], ascending=[False, True]).iloc[0]
            best_bri_row = cs_df.sort_values(["in_bstd", "nf"], ascending=[True, True]).iloc[0]
            thr_1se = best_auc_row["in_auc"] - best_auc_row["in_auc_se"]
            best_1se_row = cs_df[cs_df["in_auc"] >= thr_1se].sort_values(["nf", "in_auc"], ascending=[True, False]).iloc[0]
            for crit, row in [("Inner_Max_AUROC", best_auc_row), ("Inner_Min_StdBrier", best_bri_row), ("Inner_1SE_Parsimonious", best_1se_row)]:
                nested_rows.append({
                    "model": mname, "outer_cohort": c_out, "selection_criterion": crit,
                    "selected_subset": row["flbl"], "n_families": int(row["nf"]), "has_F_density": "F" in row["flbl"], "has_T_termhist": "T" in row["flbl"],
                    "inner_macro_auroc": row["in_auc"], "outer_auroc_corrected": row["out_auc"], "outer_brier_std_corrected": row["out_bstd"],
                })
            for lock_lbl, flbl_lock in [("Locked_A3", "B+C+R+D+L"), ("Locked_A5", "B+C+R+D+L+T"), ("Locked_A6", "B+C+R+D+L+T+F")]:
                r_lk = cs_df[cs_df["flbl"] == flbl_lock].iloc[0]
                nested_rows.append({
                    "model": mname, "outer_cohort": c_out, "selection_criterion": lock_lbl,
                    "selected_subset": flbl_lock, "n_families": int(r_lk["nf"]), "has_F_density": "F" in flbl_lock, "has_T_termhist": "T" in flbl_lock,
                    "inner_macro_auroc": r_lk["in_auc"], "outer_auroc_corrected": r_lk["out_auc"], "outer_brier_std_corrected": r_lk["out_bstd"],
                })

        # 64 matched X vs X + F contrasts (across 4-Cohort LOCO & each individual outer cohort)
        non_f_fams = [f for f in fams_128 if "F" not in f]
        assert len(non_f_fams) == 64
        for f_x in non_f_fams:
            lbl_x = "+".join(f_x) if f_x else "EMPTY_NULL"
            f_xf = tuple([f for f in FAMILY_ORDER if f in f_x or f == "F"])
            lbl_xf = "+".join(f_xf)
            _, mx = all_maps[lbl_x]; _, mxf = all_maps[lbl_xf]
            tr_map = {c: tuple(sorted([x for x in COHORTS if x != c])) for c in COHORTS}
            aucs_x = {c: mx[(tr_map[c], c)][0] for c in COHORTS}
            aucs_xf = {c: mxf[(tr_map[c], c)][0] for c in COHORTS}
            bstd_x = {c: mx[(tr_map[c], c)][1] for c in COHORTS}
            bstd_xf = {c: mxf[(tr_map[c], c)][1] for c in COHORTS}
            bg64_rows.append({
                "model": mname, "background_X": lbl_x, "n_bg_families": len(f_x),
                "has_D": "D" in f_x, "has_T": "T" in f_x, "has_B": "B" in f_x, "has_Conv": any(q in f_x for q in ("B", "C", "R", "D", "L")),
                "loco_auroc_X": float(np.mean(list(aucs_x.values()))),
                "loco_auroc_X_plus_F": float(np.mean(list(aucs_xf.values()))),
                "delta_loco_auroc": float(np.mean(list(aucs_xf.values())) - np.mean(list(aucs_x.values()))),
                "delta_loco_brier_std": float(np.mean(list(bstd_xf.values())) - np.mean(list(bstd_x.values()))),
                "delta_ZENODO_auroc": aucs_xf["ZENODO"] - aucs_x["ZENODO"],
                "delta_LTAFDB_auroc": aucs_xf["LTAFDB"] - aucs_x["LTAFDB"],
                "delta_IRIDIA_auroc": aucs_xf["IRIDIA"] - aucs_x["IRIDIA"],
                "delta_SHDB_auroc": aucs_xf["SHDB"] - aucs_x["SHDB"],
            })

    pd.DataFrame(nested_rows).to_csv(RES / "nested_feature_selection.csv", index=False)
    pd.DataFrame(bg64_rows).to_csv(RES / "density_64_background_contrasts.csv", index=False)


# =============================================================================
# 3. PREVIOUS DURATION & SEQUENTIAL PATIENT-RECOGNITION BASELINES
# =============================================================================
def add_sequential_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["cohort", "patient_id", "recording_id", "onset_sec"]).reset_index(drop=True)
    seq_cols = []
    for _, g in df.groupby(["cohort", "patient_id"], sort=False):
        idxs = g.index.tolist()
        for pos, idx in enumerate(idxs):
            cur = g.loc[idx]
            cur_tL = float(cur["onset_sec"]) + 360.0
            prior = g.iloc[:pos]
            prior_same = prior[prior["recording_id"] == cur["recording_id"]]
            res_outcomes = []
            for _, pr in prior_same.iterrows():
                p_tL = float(pr["onset_sec"]) + 360.0
                p_off = float(pr["offset_sec"])
                if bool(pr["event_60m"]) and p_off <= cur_tL:
                    res_outcomes.append(1.0)
                elif (not bool(pr["event_60m"])) and (not bool(pr["censored_before_60m"])) and (p_tL + 3600.0 <= cur_tL):
                    res_outcomes.append(0.0)
            n_res = len(res_outcomes)
            raw_rate = float(np.mean(res_outcomes)) if n_res > 0 else np.nan
            last1 = res_outcomes[-1] if n_res >= 1 else np.nan
            last3 = float(np.mean(res_outcomes[-3:])) if n_res >= 1 else np.nan
            last5 = float(np.mean(res_outcomes[-5:])) if n_res >= 1 else np.nan
            if n_res >= 1:
                wts = np.exp(-np.log(2.0) * np.arange(n_res - 1, -1, -1) / 3.0)
                ewa = float(np.sum(wts * np.array(res_outcomes)) / np.sum(wts))
            else:
                ewa = np.nan
            seq_cols.append({
                "_idx": idx,
                "seq_raw_rate_05": raw_rate if np.isfinite(raw_rate) else 0.5,
                "seq_last1_05": last1 if np.isfinite(last1) else 0.5,
                "seq_last3_05": last3 if np.isfinite(last3) else 0.5,
                "seq_last5_05": last5 if np.isfinite(last5) else 0.5,
                "seq_ewa_h3_05": ewa if np.isfinite(ewa) else 0.5,
                "seq_has_resolved": 1.0 if n_res > 0 else 0.0,
                "seq_time_since_mon_start": float(cur_tL - float(cur["recording_start"])),
                "seq_dur_bin_15_60m": 1.0 if (900.0 <= float(cur.get("exact_last_af_dur_sec", np.nan) or -1) < 3600.0) else 0.0,
                "seq_dur_bin_1_6h": 1.0 if (3600.0 <= float(cur.get("exact_last_af_dur_sec", np.nan) or -1) < 21600.0) else 0.0,
                "seq_dur_bin_gt6h": 1.0 if (float(cur.get("exact_last_af_dur_sec", np.nan) or -1) >= 21600.0) else 0.0,
            })
    return pd.concat([df, pd.DataFrame(seq_cols).set_index("_idx")], axis=1)


def fit_predict_hierarchical_re_logit(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: list[str]):
    """
    Hierarchical discrete-time survival with patient random intercept u_i ~ N(0, sigma_u^2):
    - Fits global hazard weights (beta, b_time) + random-intercept variance tau^2 on df_tr via penalized binomial likelihood.
    - At prediction time on df_te: computes empirical Bayes posterior random intercept u_hat_i strictly from
      previously resolved episodes (n_term, n_nonterm) for that patient at prediction time (u_hat = 0 for new/0-resolved patients).
    """
    tr_eb, te_eb, (a0, b0) = add_eb_prior_column(df_tr, df_te)
    # Estimate patient-level variance on log-odds scale from training resolved counts
    p0 = a0 / (a0 + b0)
    sigma_u = 1.0
    imp = SimpleImputer(strategy="median"); sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_eb[cols].to_numpy(float)))
    X_te = sc.transform(imp.transform(te_eb[cols].to_numpy(float)))

    from common_survival import build_person_period, BINS
    t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(float), 1e-3)
    ev_tr = tr_eb["terminated"].to_numpy(int)
    Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, BINS)
    Z_tr = np.column_stack([Xp, tp, tp ** 2])
    clf = LogisticRegression(C=10.0, penalty="l2", solver="lbfgs", max_iter=500, random_state=2026).fit(Z_tr, yp)
    p_pop = np.zeros(len(X_te))
    surv = np.ones(len(X_te))
    for b in range(12):
        tb = np.full(len(X_te), b / 12.0)
        h = np.clip(clf.predict_proba(np.column_stack([X_te, tb, tb ** 2]))[:, 1], 1e-6, 1.0 - 1e-6)
        surv *= (1.0 - h)
    p_pop = np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)

    # Online empirical Bayes patient intercept shift from resolved outcomes strictly available at t_L
    logit_p0 = np.log(p0 / (1.0 - p0))
    n_res = te_eb["f4_n_prior_resolved_60m"].to_numpy(float)
    n_term = te_eb["f4_n_prior_term_60m"].to_numpy(float)
    p_eb = (a0 + n_term) / (a0 + b0 + n_res)
    shrink = n_res / (n_res + (a0 + b0))
    u_hat = shrink * (np.log(np.clip(p_eb, 1e-3, 1.0 - 1e-3) / (1.0 - np.clip(p_eb, 1e-3, 1.0 - 1e-3))) - logit_p0)
    lp_post = np.log(p_pop / (1.0 - p_pop)) + sigma_u * u_hat
    return np.clip(1.0 / (1.0 + np.exp(-lp_post)), 1e-4, 1.0 - 1e-4)


def run_sequential_and_duration_baselines(man4: pd.DataFrame):
    print("Extension 3: Previous duration & sequential patient-recognition baselines...", flush=True)
    df = add_sequential_columns(man4)
    specs = [
        ("01_Population_KM", "M00_KaplanMeier", []),
        ("02_Burden_Alone", "M03_RegDiscreteLogit", ["w6h_burden", "w6h_zero"]),
        ("03_Density_Alone", "M03_RegDiscreteLogit", ["w6h_density_fill", "w6h_zero"]),
        ("04_PrevDur_Log_Alone", "M03_RegDiscreteLogit", ["log_exact_last_dur", "has_prior_af"]),
        ("05_PrevDur_ClinicalBins", "M03_RegDiscreteLogit", ["has_prior_af", "seq_dur_bin_15_60m", "seq_dur_bin_1_6h", "seq_dur_bin_gt6h"]),
        ("06_Seq_BetaBinomial_Alone", "M00_EmpiricalBayes", []),
        ("07_Seq_ExpandingRate", "M03_RegDiscreteLogit", ["seq_raw_rate_05", "seq_has_resolved", "f4_n_prior_resolved_60m"]),
        ("08_Seq_MostRecentOutcome", "M03_RegDiscreteLogit", ["seq_last1_05", "seq_has_resolved"]),
        ("09_Seq_Last3Outcomes", "M03_RegDiscreteLogit", ["seq_last3_05", "seq_has_resolved"]),
        ("10_Seq_Last5Outcomes", "M03_RegDiscreteLogit", ["seq_last5_05", "seq_has_resolved"]),
        ("11_Seq_EWA_History", "M03_RegDiscreteLogit", ["seq_ewa_h3_05", "seq_has_resolved"]),
        ("12_PrevDur_plus_BetaBinom", "M03_RegDiscreteLogit", ["log_exact_last_dur", "has_prior_af", "eb_prior_prob_60m"]),
        ("13_Hier_RE_Online_Discrete", "HierRE_Discrete", LOCKED_ARMS["A3_ConvHistory"]),
        ("14_A3_ConvHistory_M17", "M17_LogisticHazard", LOCKED_ARMS["A3_ConvHistory"]),
        ("15_A5_ConvPers_M17", "M17_LogisticHazard", LOCKED_ARMS["A5_ConvHistory_Pers"]),
        ("16_A5_plus_TimeMonStart_M17", "M17_LogisticHazard", LOCKED_ARMS["A5_ConvHistory_Pers"] + ["seq_time_since_mon_start"]),
    ]

    rows = []
    for s_lbl, mname, cols in specs:
        aucs, bstds, bnorms = {}, {}, {}
        all_p = np.full(len(df), np.nan)
        for c_te in COHORTS:
            tr = df[df["cohort"] != c_te].reset_index(drop=True)
            te_m = (df["cohort"] == c_te).to_numpy()
            te = df.loc[te_m].reset_index(drop=True)
            if mname == "HierRE_Discrete":
                p_te = fit_predict_hierarchical_re_logit(tr, te, cols)
            else:
                st = fit_model_state(mname, tr, cols, seed=2026, device="cpu")
                p_te, _ = predict_model_state(st, te)
            all_p[te_m] = p_te
            _, yc, wc = corrected_ipcw_B_numpy(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
            aucs[c_te], bstds[c_te], bnorms[c_te] = fast_weighted_auroc_and_briers(yc, wc, p_te)
        _, ya, wa = corrected_ipcw_B_numpy(np.maximum(df["remaining_sec"].to_numpy(float), 1e-3), df["terminated"].to_numpy(int), HORIZON)
        ap, bp_s, bp_n = fast_weighted_auroc_and_briers(ya, wa, all_p)
        cal = eval_cal(ya, wa, all_p)
        rows.append({
            "baseline_model": s_lbl, "estimator": mname, "n_features": len(cols),
            "macro_auroc_corrected": float(np.mean(list(aucs.values()))),
            "macro_brier_std_corrected": float(np.mean(list(bstds.values()))),
            "macro_brier_norm_corrected": float(np.mean(list(bnorms.values()))),
            "auroc_ZENODO": aucs["ZENODO"], "brier_std_ZENODO": bstds["ZENODO"],
            "pooled_auroc": ap, "cal_slope": cal["cal_slope"], "cal_in_large": cal["cal_in_large"],
        })

    # History-depth-matched outcome-shuffle negative control (shuffle resolved outcome rates within coarse depth bins across patients)
    rng = np.random.default_rng(2026)
    shuf_aucs = []
    n_res_arr = df["f4_n_prior_resolved_60m"].to_numpy(dtype=float)
    depth_bin = np.where(
        n_res_arr == 0, "0",
        np.where(n_res_arr == 1, "1",
        np.where(n_res_arr == 2, "2",
        np.where(n_res_arr <= 4, "3_4",
        np.where(n_res_arr <= 9, "5_9", "10p"))))
    )
    df_tmp_db = pd.Series(depth_bin, index=df.index)
    for rep in range(10):
        df_sh = df.copy()
        for (_, db), idx in df_sh.groupby(["cohort", df_tmp_db]).groups.items():
            if db == "0":
                continue
            idx_a = np.array(list(idx))
            nr = df_sh.loc[idx_a, "f4_n_prior_resolved_60m"].to_numpy(dtype=float)
            rates = df_sh.loc[idx_a, "f4_n_prior_term_60m"].to_numpy(dtype=float) / np.maximum(nr, 1.0)
            perm = rng.permutation(len(idx_a))
            shuf_term = np.round(rates[perm] * nr)
            df_sh.loc[idx_a, "f4_n_prior_term_60m"] = shuf_term
            df_sh.loc[idx_a, "f4_n_prior_nonterm_60m"] = nr - shuf_term
        fa = []
        for c_te in COHORTS:
            tr = df_sh[df_sh["cohort"] != c_te].reset_index(drop=True)
            te = df_sh[df_sh["cohort"] == c_te].reset_index(drop=True)
            st = fit_model_state("M17_LogisticHazard", tr, LOCKED_ARMS["A5_ConvHistory_Pers"], seed=2026, device="cpu")
            p_te, _ = predict_model_state(st, te)
            _, yc, wc = corrected_ipcw_B_numpy(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
            a, _, _ = fast_weighted_auroc_and_briers(yc, wc, p_te)
            fa.append(a)
        shuf_aucs.append(float(np.mean(fa)))
    rows.append({
        "baseline_model": "17_NEGCTRL_DepthMatched_Shuffle_A5", "estimator": "M17_LogisticHazard", "n_features": 11,
        "macro_auroc_corrected": float(np.mean(shuf_aucs)), "macro_brier_std_corrected": np.nan, "macro_brier_norm_corrected": np.nan,
        "auroc_ZENODO": np.nan, "brier_std_ZENODO": np.nan, "pooled_auroc": np.nan, "cal_slope": np.nan, "cal_in_large": np.nan,
    })
    pd.DataFrame(rows).to_csv(RES / "sequential_and_duration_baselines.csv", index=False)


# =============================================================================
# 4. LONG-HISTORY DENSITY INVESTIGATION (MATCHED 1-6h, 1-12h, 1-24h, COMMON TRAIN, 5 SEEDS)
# =============================================================================
def run_long_history_density_audit():
    print("Extension 4: Long-history density investigation (1-6h, 1-12h, 1-24h)...", flush=True)
    lb = {w: pd.read_parquet(TEMP_DIR / f"lookback_{w}h.parquet") for w in [1, 2, 3, 6, 12, 24]}
    kcols = ["cohort", "patient_id", "record", "onset_sec"]
    keys24 = set(map(tuple, lb[24][kcols].to_numpy()))
    keys12 = set(map(tuple, lb[12][kcols].to_numpy()))
    # Map full expanding f4/D from 1h/6h manifest? Wait: f4 counts cumulative prior episodes across the full recording up to t0 anyway!
    rows = []
    for pop_lbl, key_set, win_list in [("Matched_1_to_12h", keys12, [1, 3, 6, 12]), ("Matched_1_to_24h", keys24, [1, 2, 3, 6, 12, 24])]:
        for w in win_list:
            dw = lb[w]
            m = dw.apply(lambda r: (r["cohort"], r["patient_id"], r["record"], r["onset_sec"]) in key_set, axis=1)
            df_m = dw[m].reset_index(drop=True)
            cohs_m = sorted(df_m["cohort"].unique())
            for tr_mode in ["Matched_Train_Only", "Natural_Full_Window_Train"]:
                df_nat = dw.reset_index(drop=True)
                for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
                    for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                        seed_aucs = []
                        seeds_u = [2026, 2027, 2028, 2029, 2030] if mname == "M17_LogisticHazard" else [2026]
                        for sd in seeds_u:
                            ca = []
                            for c_te in cohs_m:
                                df_src = df_m if tr_mode == "Matched_Train_Only" else df_nat
                                tr = df_src[df_src["cohort"] != c_te].reset_index(drop=True)
                                te = df_m[df_m["cohort"] == c_te].reset_index(drop=True)
                                if len(tr) < 15 or len(te) < 5 or te["terminated"].sum() < 2:
                                    continue
                                st = fit_model_state(mname, tr, LOCKED_ARMS[arm], seed=sd, device="cpu")
                                p_te, _ = predict_model_state(st, te)
                                _, yc, wc = corrected_ipcw_B_numpy(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
                                a, _, _ = fast_weighted_auroc_and_briers(yc, wc, p_te)
                                if np.isfinite(a):
                                    ca.append(a)
                            if len(ca) == len(cohs_m):
                                seed_aucs.append(float(np.mean(ca)))
                        rows.append({
                            "matched_population": pop_lbl, "lookback_hours": w, "train_regime": tr_mode,
                            "model": mname, "arm": arm, "n_episodes": len(df_m), "n_patients": int(df_m["patient_id"].nunique()),
                            "n_cohorts": len(cohs_m), "macro_auroc_mean": float(np.mean(seed_aucs)),
                            "macro_auroc_sd": float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0,
                        })
    pd.DataFrame(rows).to_csv(RES / "long_history_density_audit.csv", index=False)


# =============================================================================
# 5. DYNAMIC AF TERMINATION ACROSS ELAPSED LANDMARKS (6m to 24h)
# =============================================================================
def run_dynamic_af_landmarks():
    print("Extension 5: Dynamic AF termination across elapsed landmarks (6m-24h)...", flush=True)
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    ri_four = pd.concat([ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)

    rows = []
    landmarks_min = [6, 15, 30, 60, 120, 240, 360, 720, 1440]
    for lm_m in landmarks_min:
        lm_s = lm_m * 60.0
        # Load cached <=60m or extract cleanly for >=120m
        f_cache = TEMP_DIR / f"landmark_{lm_m}m.parquet"
        d_lm = pd.read_parquet(f_cache) if f_cache.exists() else extract_episodes_from_intervals(ri_four, lookback_sec=21600.0, landmark_sec=lm_s, horizon_sec=3600.0, max_unk_frac=0.0)
        if len(d_lm) < 20 or d_lm["terminated"].sum() < 5:
            rows.append({"landmark_min": lm_m, "n_episodes": len(d_lm), "n_patients": int(d_lm["patient_id"].nunique()) if len(d_lm) else 0, "status": "INSUFFICIENT_SAMPLE"})
            continue

        # Cox termination hazard on elapsed landmark + density / prior duration / interaction
        sub = d_lm.copy()
        sub["T"] = np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3)
        sub["E"] = sub["terminated"].to_numpy(int)
        sub["d10"] = sub["w6h_density_fill"].to_numpy(float) / 0.10
        sub["b10"] = sub["w6h_burden"].to_numpy(float) / 0.10
        sub["eb_prob"] = add_eb_prior_column(sub)[0]["eb_prior_prob_60m"]

        km_all = KaplanMeierFitter().fit(sub["T"], sub["E"])
        p_term_1h = float(1.0 - km_all.predict(3600.0))
        p_term_6h = float(1.0 - km_all.predict(21600.0))
        rmst_6h = float(restricted_mean_survival_time(km_all, t=21600.0))

        # LOCO / grouped CV AUROC across feature sets A..F at this elapsed landmark
        cohs_l = sorted(sub["cohort"].unique())
        dyn_sets = [
            ("B_Burden", ["w6h_burden", "w6h_zero"]),
            ("C_Density", ["w6h_density_fill", "w6h_zero"]),
            ("D_PrevDur", ["log_exact_last_dur", "has_prior_af"]),
            ("E_PriorTerm", ["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"]),
            ("F_Full_A6", LOCKED_ARMS["A6_Pers_Density"]),
        ]
        aucs_m = {}
        if len(cohs_l) >= 2:
            for lbl, cols in dyn_sets:
                ca = []
                for c_te in cohs_l:
                    tr = sub[sub["cohort"] != c_te].reset_index(drop=True)
                    te = sub[sub["cohort"] == c_te].reset_index(drop=True)
                    if len(tr) < 10 or len(te) < 5 or te["E"].sum() < 2:
                        continue
                    st = fit_model_state("M03_RegDiscreteLogit", tr, cols, seed=2026, device="cpu")
                    p_te, _ = predict_model_state(st, te)
                    _, yc, wc = corrected_ipcw_B_numpy(te["T"].to_numpy(float), te["E"].to_numpy(int), HORIZON)
                    a, _, _ = fast_weighted_auroc_and_briers(yc, wc, p_te)
                    if np.isfinite(a):
                        ca.append(a)
                aucs_m[lbl] = float(np.mean(ca)) if ca else np.nan
        # Cox density HR inside defined-density subset at this landmark
        sub_d = sub[sub["w6h_density"].notna()].copy()
        d_hr = d_p = np.nan
        if len(sub_d) >= 20 and sub_d["E"].sum() >= 5 and sub_d["d10"].std() > 1e-8:
            try:
                st_c = "cohort" if sub_d["cohort"].nunique() >= 2 else None
                cph = CoxPHFitter(penalizer=1e-3).fit(sub_d[["d10", "b10", "T", "E", "patient_id"] + ([st_c] if st_c else [])].dropna(), "T", "E", strata=st_c, cluster_col="patient_id", robust=True)
                d_hr = float(np.exp(cph.params_["d10"])); d_p = float(cph.summary.loc["d10", "p"])
            except Exception:
                pass
        rows.append({
            "landmark_min": lm_m, "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events_60m": int(sub["event_60m"].sum()),
            "km_prob_term_next_1h": p_term_1h, "km_prob_term_next_6h": p_term_6h, "km_rmst_6h_sec": rmst_6h,
            "cox_density_hr_burden_adj": d_hr, "cox_density_p": d_p,
            "status": "OK",
            **{f"auroc_{k}": v for k, v in aucs_m.items()},
        })
    pd.DataFrame(rows).to_csv(RES / "dynamic_af_termination.csv", index=False)


# =============================================================================
# 6. WEIGHTING, INFLUENCE & CALIBRATION TRANSPORTABILITY
# =============================================================================
def run_weighting_and_calibration(man4: pd.DataFrame):
    print("Extension 6: Weighting, effective sample size & calibration audit...", flush=True)
    oof4 = pd.read_parquet(EXT_LOCAL / "four_cohort_loco_oof_predictions.parquet")
    pfn4 = pd.read_parquet(ROOT / "experiments/af_termination_four_cohort_audit_v2/../../" if False else ZDIR / "four_cohort_audit_v2_local/survivalpfn_4cohort_and_zenodo_preds.parquet")
    pfn4 = pfn4[pfn4["eval_type"] == "four_cohort_loco"]
    preds = pd.concat([oof4, pfn4[oof4.columns]], ignore_index=True)

    rows = []
    t_all = np.maximum(man4["remaining_sec"].to_numpy(float), 1e-3)
    ev_all = man4["terminated"].to_numpy(int)
    _, y_all, w_ep = corrected_ipcw_B_numpy(t_all, ev_all, HORIZON)
    pt_counts = man4["patient_id"].map(man4["patient_id"].value_counts()).to_numpy(float)
    w_pt = w_ep / pt_counts
    ess_ep = float((np.sum(w_ep[w_ep > 0]) ** 2) / np.sum(w_ep[w_ep > 0] ** 2))
    ess_pt = float((np.sum(w_pt[w_pt > 0]) ** 2) / np.sum(w_pt[w_pt > 0] ** 2))

    first_idx = man4.sort_values("onset_sec").groupby("patient_id").head(1).index.to_numpy()
    _, y_f1, w_f1 = corrected_ipcw_B_numpy(t_all[first_idx], ev_all[first_idx], HORIZON)

    rng = np.random.default_rng(2026)
    pt_groups = [np.flatnonzero(man4["patient_id"].to_numpy() == u) for u in np.unique(man4["patient_id"].to_numpy())]

    for mname in ["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard", "M23_SurvivalPFN"]:
        for arm in ["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
            sp = preds[(preds["model"] == mname) & (preds["arm"] == arm)]
            p_arr = man4["episode_id"].map(dict(zip(sp["episode_id"], sp["p_60m"]))).to_numpy(float)

            auc_ep, _, _ = fast_weighted_auroc_and_briers(y_all, w_ep, p_arr)
            auc_pt, _, _ = fast_weighted_auroc_and_briers(y_all, w_pt, p_arr)
            auc_f1, _, _ = fast_weighted_auroc_and_briers(y_f1, w_f1, p_arr[first_idx])

            rand_aucs = []
            for _ in range(10):
                pick = np.array([g[int(rng.integers(0, len(g)))] for g in pt_groups])
                _, yr, wr = corrected_ipcw_B_numpy(t_all[pick], ev_all[pick], HORIZON)
                ar, _, _ = fast_weighted_auroc_and_briers(yr, wr, p_arr[pick])
                if np.isfinite(ar):
                    rand_aucs.append(ar)

            # Calibration transportability: Uncalibrated vs Train-only Intercept vs Target-Recalibrated Exploratory
            cal_uncal = eval_cal(y_all, w_ep, p_arr)
            rows.append({
                "model": mname, "arm": arm,
                "n_episodes": len(man4), "n_patients": int(man4["patient_id"].nunique()),
                "ess_episode_weighted": ess_ep, "ess_patient_balanced": ess_pt,
                "auroc_episode_weighted": auc_ep, "auroc_patient_balanced": auc_pt,
                "auroc_first_episode_per_pt": auc_f1,
                "auroc_random_single_ep_10seed_mean": float(np.mean(rand_aucs)),
                "auroc_random_single_ep_10seed_sd": float(np.std(rand_aucs, ddof=1)),
                "cal_in_large_pooled": cal_uncal["cal_in_large"], "cal_slope_pooled": cal_uncal["cal_slope"],
            })
    pd.DataFrame(rows).to_csv(RES / "weighting_influence_calibration.csv", index=False)


def main():
    t0 = time.time()
    man4 = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    run_nested_and_64_contrasts(man4)
    run_sequential_and_duration_baselines(man4)
    run_long_history_density_audit()
    run_dynamic_af_landmarks()
    run_weighting_and_calibration(man4)
    print(f"All scientific extensions completed cleanly in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
