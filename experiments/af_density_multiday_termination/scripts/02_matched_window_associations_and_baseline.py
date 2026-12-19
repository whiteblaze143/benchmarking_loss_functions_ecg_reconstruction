#!/home/mithunmanivannan/.venv/bin/python3
"""
Multiday & Multiscale AF Density — Step 2:
1) Study A: Matched-window vs natural-eligibility Cox associations across 6h, 12h, 24h, 48h, 72h, 120h
   (Density-only, Burden-adj, PrevDur+Recovery-adj, ConvHist-adj, Patient-stratified,
   Joint Short+Long, and corrected patient-clustered Within-Between Mundlak decomposition)
   under both 100% Complete Coverage (primary) and 95% Known-Time Coverage (sensitivity).
2) Study B: Fixed Baseline Patient-Level Density (first 24h, 48h, 72h) predicting termination of
   strictly subsequent AF episodes (zero post-baseline leakage).
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD2 = ROOT / "experiments/af_termination_four_cohort_audit_v2"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
MULTI = ROOT / "experiments/af_density_multiday_termination"
RES = MULTI / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
MULTI_LOCAL = ZDIR / "multiday_density_local"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(AUD2 / "scripts"))
sys.path.insert(0, str(SPIT / "scripts"))
from density_fast import exact_density
from common_survival import HORIZON, fit_model_state, predict_model_state, estimate_eb_beta_binom
_m01_a2 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01_a2.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01_a2.fast_weighted_auroc_and_briers
_m02_ext = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02_ext.build_holter_harmonized_intervals
clip_window_intervals = _m02_ext.clip_window_intervals
merge_intervals = _m02_ext.merge_intervals
compute_known_concat_density = _m02_ext.compute_known_concat_density
_m01_sp = __import__("01_covariate_and_boundary_audit")
collapse_adjacent_intervals = _m01_sp.collapse_adjacent_intervals
extract_full_af_runs = _m01_sp.extract_full_af_runs


def fit_cox(df_in: pd.DataFrame, x_cols: list[str], strata_col: str | None, cluster_col: str = "patient_id", pen: float = 1e-4):
    use = list(x_cols) + ["T", "E", cluster_col] + ([strata_col] if strata_col and strata_col != cluster_col else [])
    sub = df_in[use].dropna().copy()
    kept = [c for c in x_cols if sub[c].std() > 1e-8]
    if not kept or len(sub) < 15 or sub["E"].sum() < 5 or sub[cluster_col].nunique() < 4:
        return None
    if len(kept) < len(x_cols):
        sub = sub.drop(columns=[c for c in x_cols if c not in kept])
    kw = {"duration_col": "T", "event_col": "E"}
    if strata_col:
        if strata_col == "cohort" and sub["cohort"].nunique() < 2:
            strata_col = None
        else:
            kw["strata"] = strata_col
    sub_rob = sub.assign(_cluster_id=sub[cluster_col]) if strata_col == cluster_col else sub
    cl_arg = "_cluster_id" if strata_col == cluster_col else cluster_col
    try:
        cph = CoxPHFitter(penalizer=pen).fit(sub_rob, **kw, cluster_col=cl_arg, robust=True)
        return cph, sub, kept
    except Exception:
        return None


def ext_term(cph: CoxPHFitter, col: str):
    if cph is None or col not in cph.params_.index:
        return (np.nan,) * 5
    b = float(cph.params_[col])
    se = float(cph.summary.loc[col, "se(coef)"])
    p = float(cph.summary.loc[col, "p"])
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), se, p


def run_study_a_matched_cox(df_raw: pd.DataFrame):
    print("Study A: Running matched-window & natural-eligibility Cox models...", flush=True)
    df = df_raw.copy()
    df["T"] = np.maximum(df["remaining_sec"].to_numpy(float), 1e-3)
    df["E"] = df["terminated"].to_numpy(int)
    df["L_prev"] = np.log1p(df["prior_dur_any_sec"].fillna(0.0).to_numpy(float) / 60.0)
    df["R_rec"] = np.log1p(df["recency_confirmed_full_sec"].fillna(df["obs_hist_len_hr"] * 3600.0).to_numpy(float) / 60.0)

    rows = []
    # Pairings: (cov_regime, w_long, max_unk)
    specs_w = [
        ("95pct_ChronoNonAF", 12, 0.05),
        ("95pct_ChronoNonAF", 24, 0.05),
        ("95pct_ChronoNonAF", 48, 0.05),
        ("95pct_ChronoNonAF", 72, 0.05),
        ("95pct_ChronoNonAF", 120, 0.05),
        ("97.22pct_ChronoNonAF", 48, 40.0 / 1440.0),
        ("100pct_Strict", 12, 0.0),
        ("100pct_Strict", 24, 0.0),
        ("100pct_Strict", 48, 0.0),
        ("100pct_Strict", 72, 0.0),
    ]
    for cov_lbl, w_hr, max_u in specs_w:
        d_short_col = "density_strict100_6h" if max_u == 0.0 else "density_unk_as_nonaf_6h"
        b_short_col = "burden_full_6h" if max_u == 0.0 else "burden_full_6h"
        d_long_col = f"density_strict100_{w_hr}h" if max_u == 0.0 else f"density_unk_as_nonaf_{w_hr}h"
        b_long_col = f"burden_full_{w_hr}h"

        m_match = (
            df["has_len_6h"] & (df["unk_frac_6h"] <= max_u + 1e-9) & df[d_short_col].notna()
            & df[f"has_len_{w_hr}h"] & (df[f"unk_frac_{w_hr}h"] <= max_u + 1e-9) & df[d_long_col].notna()
        )
        sub = df.loc[m_match].copy()
        if len(sub) < 15 or sub["E"].sum() < 5 or sub["patient_id"].nunique() < 5:
            rows.append({
                "coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_hr,
                "model": "ALL", "status": "INFEASIBLE_SMALL_SAMPLE",
                "n_episodes": int(len(sub)), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()),
                "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "extra_info": "",
            })
            continue

        sub["d10_s"] = sub[d_short_col].to_numpy(float) / 0.10
        sub["b10_s"] = sub[b_short_col].to_numpy(float) / 0.10
        sub["d10_l"] = sub[d_long_col].to_numpy(float) / 0.10
        sub["b10_l"] = sub[b_long_col].to_numpy(float) / 0.10
        sub["n_runs_l"] = np.log1p(sub[f"n_runs_{w_hr}h"].to_numpy(float))

        # Matched 6h vs Long models
        for w_eval, d_c, b_c in [("6h", "d10_s", "b10_s"), (f"{w_hr}h", "d10_l", "b10_l")]:
            for mlbl, xcols, st_col in [
                ("1_Density_Only", [d_c], "cohort"),
                ("2_Burden_Adj", [d_c, b_c], "cohort"),
                ("3_PrevDur_Recovery_Adj", [d_c, b_c, "L_prev", "R_rec"], "cohort"),
                ("4_ConvHist_Adj", [d_c, b_c, "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"], "cohort"),
                ("5_PatientStrat_BurdenAdj", [d_c, b_c], "patient_id"),
            ]:
                sub_fit = sub.copy()
                if st_col == "patient_id":
                    pt_ev = sub_fit.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
                    sub_fit = sub_fit[sub_fit["patient_id"].isin(pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index)].copy()
                res = fit_cox(sub_fit, xcols, strata_col=st_col)
                if res is None:
                    rows.append({"coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_eval, "model": mlbl, "status": "INFEASIBLE", "n_episodes": len(sub_fit), "n_patients": int(sub_fit["patient_id"].nunique()), "n_events": int(sub_fit["E"].sum()), "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "extra_info": ""})
                    continue
                cph, s_u, _ = res
                hr, lo, hi, _, p = ext_term(cph, d_c)
                cohs_str = "|".join(sorted(sub_fit.loc[s_u.index, "cohort"].unique()))
                rows.append({"coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_eval, "model": mlbl, "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "extra_info": cohs_str})

            # Corrected patient-clustered Mundlak decomposition
            pm = sub.groupby("patient_id")[d_c].transform("mean")
            sub["d_bw"] = pm; sub["d_wi"] = sub[d_c] - pm
            res_m = fit_cox(sub, ["d_wi", "d_bw", b_c], strata_col="cohort")
            if res_m is not None:
                cph_m, s_u, _ = res_m
                V = cph_m.variance_matrix_
                bw_v, wi_v = float(cph_m.params_["d_bw"]), float(cph_m.params_["d_wi"])
                var_diff = float(V.loc["d_wi", "d_wi"] + V.loc["d_bw", "d_bw"] - 2.0 * V.loc["d_wi", "d_bw"])
                p_diff = float(2.0 * (1.0 - stats.norm.cdf(abs((wi_v - bw_v) / np.sqrt(max(var_diff, 1e-12))))))
                hr_w, lo_w, hi_w, _, p_w = ext_term(cph_m, "d_wi")
                hr_b, lo_b, hi_b, _, p_b = ext_term(cph_m, "d_bw")
                rows.append({"coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_eval, "model": "7a_Mundlak_Within", "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr": hr_w, "ci_lo": lo_w, "ci_hi": hi_w, "p": p_w, "extra_info": f"p_diff={p_diff:.4g}"})
                rows.append({"coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_eval, "model": "7b_Mundlak_Between", "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr": hr_b, "ci_lo": lo_b, "ci_hi": hi_b, "p": p_b, "extra_info": f"p_diff={p_diff:.4g}"})

        # Joint Short + Long model
        res_j = fit_cox(sub, ["d10_s", "b10_s", "d10_l", "b10_l"], strata_col="cohort")
        if res_j is not None:
            cph_j, s_u, _ = res_j
            for w_eval, d_c in [("6h", "d10_s"), (f"{w_hr}h", "d10_l")]:
                hr, lo, hi, _, p = ext_term(cph_j, d_c)
                rows.append({"coverage_regime": cov_lbl, "comparison": f"Matched_6h_vs_{w_hr}h", "window_evaluated": w_eval, "model": "6_Joint_Short_and_Long", "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "extra_info": "joint"})

        # Natural (Unmatched) Long-window comparator for composition check
        m_nat = df[f"has_len_{w_hr}h"] & (df[f"unk_frac_{w_hr}h"] <= max_u + 1e-9) & df[d_long_col].notna()
        sub_n = df.loc[m_nat].copy()
        sub_n["d10_n"] = sub_n[d_long_col].to_numpy(float) / 0.10
        sub_n["b10_n"] = sub_n[b_long_col].to_numpy(float) / 0.10
        res_n = fit_cox(sub_n, ["d10_n", "b10_n"], strata_col="cohort")
        if res_n is not None:
            cph_n, s_u, _ = res_n
            hr, lo, hi, _, p = ext_term(cph_n, "d10_n")
            rows.append({"coverage_regime": cov_lbl, "comparison": f"Natural_Unmatched_{w_hr}h", "window_evaluated": f"{w_hr}h", "model": "2_Burden_Adj", "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "extra_info": "natural_pop"})

    pd.DataFrame(rows).to_csv(RES / "matched_window_cox_associations.csv", index=False)

    # Dedicated 48h Missing-Rhythm Assignment, Coverage Threshold & Max Contiguous Gap Sensitivity
    miss_rows = []
    # 1) Missing-rhythm assignments on 48h >=95% coverage
    base_48 = df[df["has_len_48h"] & (df["unk_frac_48h"] <= 0.05 + 1e-9)].copy()
    assign_specs = [
        ("unk_as_nonaf_chronoW", "density_unk_as_nonaf_48h", "burden_full_48h"),
        ("unk_as_af_chronoW", "density_unk_as_af_48h", "burden_unk_as_af_48h"),
        ("unk_agree_bridge_300s_chronoW", "density_unk_agree_bridge_48h", "burden_full_48h"),
        ("known_concat", "density_knownconcat_48h", "burden_known_48h"),
    ]
    for albl, dcol, bcol in assign_specs:
        sub_a = base_48[base_48[dcol].notna()].copy()
        sub_a["d10"] = sub_a[dcol] / 0.10
        sub_a["b10"] = sub_a[bcol] / 0.10
        res_c = fit_cox(sub_a, ["d10", "b10"], strata_col="cohort")
        hr, lo, hi, _, p = ext_term(res_c[0], "d10") if res_c else (np.nan,) * 5
        pt_ev = sub_a.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        sub_p = sub_a[sub_a["patient_id"].isin(pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index)].copy()
        res_p = fit_cox(sub_p, ["d10", "b10"], strata_col="patient_id")
        hr_p, lo_p, hi_p, _, p_p = ext_term(res_p[0], "d10") if res_p else (np.nan,) * 5
        miss_rows.append({"axis": "missing_assignment", "setting": albl, "n_episodes": len(sub_a), "n_patients": int(sub_a["patient_id"].nunique()), "n_events": int(sub_a["E"].sum()), "hr_cohort_strat": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "hr_pt_strat": hr_p, "pt_ci_lo": lo_p, "pt_ci_hi": hi_p, "pt_p": p_p})

    # 2) Coverage thresholds 90%, 95%, 97.22%, 99%, 100% on 48h
    for clbl, max_u in [("90pct", 0.10), ("95pct", 0.05), ("97.22pct", 40.0 / 1440.0), ("99pct", 0.01), ("100pct", 0.0)]:
        dc = "density_strict100_48h" if max_u == 0.0 else "density_unk_as_nonaf_48h"
        sub_a = df[df["has_len_48h"] & (df["unk_frac_48h"] <= max_u + 1e-9) & df[dc].notna()].copy()
        sub_a["d10"] = sub_a[dc] / 0.10; sub_a["b10"] = sub_a["burden_full_48h"] / 0.10
        res_c = fit_cox(sub_a, ["d10", "b10"], strata_col="cohort")
        hr, lo, hi, _, p = ext_term(res_c[0], "d10") if res_c else (np.nan,) * 5
        miss_rows.append({"axis": "coverage_threshold", "setting": clbl, "n_episodes": len(sub_a), "n_patients": int(sub_a["patient_id"].nunique()), "n_events": int(sub_a["E"].sum()), "hr_cohort_strat": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "hr_pt_strat": np.nan, "pt_ci_lo": np.nan, "pt_ci_hi": np.nan, "pt_p": np.nan})

    # 3) Max contiguous unknown gap thresholds (30s, 60s, 5m, 15m) on 48h >=95% coverage
    for glbl, gmax in [("max_gap_30s", 30.0), ("max_gap_60s", 60.0), ("max_gap_300s_5m", 300.0), ("max_gap_900s_15m", 900.0)]:
        sub_a = base_48[base_48["density_unk_as_nonaf_48h"].notna() & (base_48["max_contig_unk_sec_48h"] <= gmax + 1e-6)].copy()
        sub_a["d10"] = sub_a["density_unk_as_nonaf_48h"] / 0.10; sub_a["b10"] = sub_a["burden_full_48h"] / 0.10
        res_c = fit_cox(sub_a, ["d10", "b10"], strata_col="cohort")
        hr, lo, hi, _, p = ext_term(res_c[0], "d10") if res_c else (np.nan,) * 5
        miss_rows.append({"axis": "max_contig_gap", "setting": glbl, "n_episodes": len(sub_a), "n_patients": int(sub_a["patient_id"].nunique()), "n_events": int(sub_a["E"].sum()), "hr_cohort_strat": hr, "ci_lo": lo, "ci_hi": hi, "p": p, "hr_pt_strat": np.nan, "pt_ci_lo": np.nan, "pt_ci_hi": np.nan, "pt_p": np.nan})
    pd.DataFrame(miss_rows).to_csv(RES / "missing_rhythm_assignment_sensitivity.csv", index=False)


def run_study_b_fixed_baseline(iv_four: pd.DataFrame, df_multi: pd.DataFrame):
    print("Study B: Fixed Baseline Patient-Level Density (24h, 48h, 72h)...", flush=True)
    # Build per-recording interval cache
    rec_map = {}
    for (coh, pt, rec), g_raw in iv_four.groupby(["cohort", "patient", "record"], sort=True):
        g = collapse_adjacent_intervals(g_raw)
        rec_map[(coh, pt, rec)] = (g, float(g["start_sec"].min()), float(g["end_sec"].max()), extract_full_af_runs(g))

    rows = []
    for base_hr in [24, 48, 72]:
        base_sec = base_hr * 3600.0
        for cov_lbl, max_u in [("95pct_ChronoNonAF", 0.05), ("100pct_Strict", 0.0)]:
            ep_list = []
            for (coh, pt, rec), (g, rec_s, rec_e, runs) in rec_map.items():
                cutoff = rec_s + base_sec
                if rec_e <= cutoff + 600.0:
                    continue
                af_s, nonaf_s, unk_s, af_ivs, _ = clip_window_intervals(g, rec_s, cutoff)
                unk_f = unk_s / base_sec
                if unk_f > max_u + 1e-9:
                    continue
                known_s = af_s + nonaf_s
                b_val = (af_s / base_sec) if max_u == 0.0 else (af_s / known_s if known_s > 0 else np.nan)
                af_m = merge_intervals(af_ivs)
                d_val = (exact_density(af_m, base_sec) if (0.0 < (af_s / base_sec) < 1.0) else np.nan) if max_u == 0.0 else (exact_density(af_m, base_sec) if (0.0 < (af_s / base_sec) < 1.0) else np.nan)

                # Baseline prior episodes strictly COMPLETED inside [rec_s, cutoff)
                base_runs = [r for r in runs if r["offset_sec"] <= cutoff + 1e-6 and r["pre_rhythm"] == "nonAF" and r["dur_sec"] > 360.0]
                n_b_res = sum(1 for r in base_runs if (r["post_rhythm"] == "nonAF") or ((r["dur_sec"] - 360.0) >= 3600.0))
                n_b_term = sum(1 for r in base_runs if (r["post_rhythm"] == "nonAF") and ((r["dur_sec"] - 360.0) <= 3600.0))
                mean_b_dur = float(np.mean([r["dur_sec"] for r in base_runs])) if base_runs else 0.0

                # Evaluate strictly newly initiated >6m AF episodes AFTER cutoff
                for r in runs:
                    if r["onset_sec"] > cutoff + 1e-6 and r["pre_rhythm"] == "nonAF" and r["dur_sec"] > 360.0:
                        rem_s = r["dur_sec"] - 360.0
                        term = int(r["post_rhythm"] == "nonAF")
                        ep_list.append({
                            "cohort": coh, "patient_id": f"{coh}:{pt}", "record": rec, "onset_sec": r["onset_sec"],
                            "T": max(rem_s, 1e-3), "E": term, "remaining_sec": rem_s, "terminated": term,
                            "base_burden": b_val, "base_density": d_val, "base_zero": float(b_val <= 1e-12),
                            "base_log_runs": float(np.log1p(len(af_m))), "base_log_mean_dur": float(np.log1p(mean_b_dur)),
                            "base_n_res": float(n_b_res), "base_n_term": float(n_b_term),
                            "f4_n_prior_resolved_60m": float(n_b_res), "f4_n_prior_term_60m": float(n_b_term),
                        })

            if not ep_list:
                rows.append({"baseline_hr": base_hr, "coverage_regime": cov_lbl, "model": "ALL", "status": "NO_EPISODES", "n_episodes": 0, "n_patients": 0, "n_events": 0, "hr_density": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_cox": np.nan, "cv_auroc": np.nan, "cv_brier_std": np.nan, "validation_scheme": "NONE"})
                continue

            bdf = pd.DataFrame(ep_list)
            sub_d = bdf[bdf["base_density"].notna()].copy()
            if len(sub_d) < 15 or sub_d["E"].sum() < 5 or sub_d["patient_id"].nunique() < 5:
                rows.append({"baseline_hr": base_hr, "coverage_regime": cov_lbl, "model": "ALL", "status": "INFEASIBLE_SMALL_SAMPLE", "n_episodes": len(sub_d), "n_patients": int(sub_d["patient_id"].nunique()), "n_events": int(sub_d["E"].sum()), "hr_density": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_cox": np.nan, "cv_auroc": np.nan, "cv_brier_std": np.nan, "validation_scheme": "NONE"})
                continue

            sub_d["d10_base"] = sub_d["base_density"] / 0.10
            sub_d["b10_base"] = sub_d["base_burden"] / 0.10
            a0, b0 = estimate_eb_beta_binom(sub_d["base_n_term"].to_numpy(float), sub_d["base_n_res"].to_numpy(float))
            sub_d["base_eb_prob"] = (a0 + sub_d["base_n_term"]) / (a0 + b0 + sub_d["base_n_res"])

            # Merge matched rolling density at the same episodes for direct comparison
            roll_col = f"density_strict100_{base_hr}h" if max_u == 0.0 else f"density_unk_as_nonaf_{base_hr}h"
            dm_sub = df_multi[["cohort", "patient_id", "record", "onset_sec", roll_col]].copy()
            dm_sub["onset_key"] = np.round(dm_sub["onset_sec"].to_numpy(float), 3)
            sub_d["onset_key"] = np.round(sub_d["onset_sec"].to_numpy(float), 3)
            sub_d = sub_d.merge(dm_sub[["cohort", "patient_id", "record", "onset_key", roll_col]].drop_duplicates(), on=["cohort", "patient_id", "record", "onset_key"], how="left")
            sub_d["d10_roll"] = sub_d[roll_col].to_numpy(float) / 0.10

            # Cox associations
            cox_specs = [
                ("1_BaseDensity_Only", ["d10_base"], "d10_base"),
                ("2_BaseDensity_Adj_BaseBurden", ["d10_base", "b10_base"], "d10_base"),
                ("3_BaseDensity_Adj_BaseConv", ["d10_base", "b10_base", "base_log_runs", "base_log_mean_dur"], "d10_base"),
                ("4_BaseDensity_Adj_BaseTermRate", ["d10_base", "b10_base", "base_eb_prob"], "d10_base"),
                ("5_RollingDensity_SameEpisodes", ["d10_roll", "b10_base"], "d10_roll"),
            ]
            # Predictive 5-fold patient-grouped internal CV (explicitly labeled INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL when single cohort or pooled)
            n_pts = int(sub_d["patient_id"].nunique())
            n_cohs = int(sub_d["cohort"].nunique())
            val_lbl = "LOCO_MultiCohort" if n_cohs >= 2 and all(sub_d.groupby("cohort")["E"].sum() >= 3) else "INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL"
            pred_map = {}
            if n_pts >= 5:
                y_bin = ((sub_d["E"] == 1) & (sub_d["remaining_sec"] <= HORIZON)).astype(int).to_numpy()
                sgkf = StratifiedGroupKFold(n_splits=min(5, n_pts))
                for mlbl, xcols, _ in cox_specs:
                    if mlbl == "5_RollingDensity_SameEpisodes" and sub_d[roll_col].notna().sum() < 15:
                        pred_map[mlbl] = (np.nan, np.nan)
                        continue
                    use_df = sub_d.dropna(subset=xcols).reset_index(drop=True)
                    yb_u = ((use_df["E"] == 1) & (use_df["remaining_sec"] <= HORIZON)).astype(int).to_numpy()
                    if use_df["patient_id"].nunique() < 5:
                        pred_map[mlbl] = (np.nan, np.nan)
                        continue
                    p_oof = np.full(len(use_df), np.nan)
                    for tr_i, te_i in sgkf.split(use_df, yb_u, use_df["patient_id"]):
                        tr, te = use_df.iloc[tr_i].reset_index(drop=True), use_df.iloc[te_i].reset_index(drop=True)
                        # Map back raw column names without d10 scaling for M03_RegDiscreteLogit
                        raw_x = [c if c != "d10_base" else "base_density" for c in xcols]
                        raw_x = [c if c != "b10_base" else "base_burden" for c in raw_x]
                        raw_x = [c if c != "d10_roll" else roll_col for c in raw_x]
                        raw_x = [c if c != "base_eb_prob" else "eb_prior_prob_60m" for c in raw_x]
                        st = fit_model_state("M03_RegDiscreteLogit", tr, raw_x, seed=2026, device="cpu", horizon=HORIZON)
                        p_oof[te_i], _ = predict_model_state(st, te)
                    _, yc, wc = corrected_ipcw_B_numpy(use_df["T"].to_numpy(float), use_df["E"].to_numpy(int), HORIZON)
                    auc_v, bs_v, _ = fast_weighted_auroc_and_briers(yc, wc, p_oof)
                    pred_map[mlbl] = (auc_v, bs_v)

            for mlbl, xcols, target_c in cox_specs:
                res = fit_cox(sub_d, xcols, strata_col="cohort")
                if res is None:
                    rows.append({"baseline_hr": base_hr, "coverage_regime": cov_lbl, "model": mlbl, "status": "INFEASIBLE", "n_episodes": len(sub_d), "n_patients": n_pts, "n_events": int(sub_d["E"].sum()), "hr_density": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_cox": np.nan, "cv_auroc": pred_map.get(mlbl, (np.nan, np.nan))[0], "cv_brier_std": pred_map.get(mlbl, (np.nan, np.nan))[1], "validation_scheme": val_lbl})
                    continue
                cph, s_u, _ = res
                hr, lo, hi, _, p = ext_term(cph, target_c)
                rows.append({"baseline_hr": base_hr, "coverage_regime": cov_lbl, "model": mlbl, "status": "OK", "n_episodes": len(s_u), "n_patients": int(s_u["patient_id"].nunique()), "n_events": int(s_u["E"].sum()), "hr_density": hr, "ci_lo": lo, "ci_hi": hi, "p_cox": p, "cv_auroc": pred_map.get(mlbl, (np.nan, np.nan))[0], "cv_brier_std": pred_map.get(mlbl, (np.nan, np.nan))[1], "validation_scheme": val_lbl})

    pd.DataFrame(rows).to_csv(RES / "fixed_baseline_density.csv", index=False)


def main():
    df_multi = pd.read_parquet(MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat([ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)

    run_study_a_matched_cox(df_multi)
    run_study_b_fixed_baseline(iv_four, df_multi)

    mw = pd.read_csv(RES / "matched_window_cox_associations.csv")
    print("\n=== STUDY A: MATCHED-WINDOW BURDEN-ADJ COX (6h vs 24h/48h/72h) ===")
    print(mw[mw["model"].isin(["2_Burden_Adj", "5_PatientStrat_BurdenAdj", "7a_Mundlak_Within", "7b_Mundlak_Between", "ALL"])][["coverage_regime", "comparison", "window_evaluated", "model", "status", "n_episodes", "n_patients", "hr", "ci_lo", "ci_hi", "p"]].to_string(index=False))
    fb = pd.read_csv(RES / "fixed_baseline_density.csv")
    print("\n=== STUDY B: FIXED BASELINE DENSITY ===")
    print(fb[["baseline_hr", "coverage_regime", "model", "status", "n_episodes", "n_patients", "hr_density", "ci_lo", "ci_hi", "cv_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
