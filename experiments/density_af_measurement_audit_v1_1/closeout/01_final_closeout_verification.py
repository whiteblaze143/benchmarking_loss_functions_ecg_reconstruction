#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF Final Closeout Verification:
1. Canonical rhythm provenance & 620 vs 618 reconciliation
2. Primary (618) and corrected sustained-spell (30s, 60s, 300s) endpoint & landmark validity
3. Final timescale verification on identical 261-episode, 61-patient Pop C (raw vs harmonized runs + conv-adjusted bootstrap)
4. Continuous-time Butkuviene grid convergence & optimizer gradient diagnostics
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import optimize, special
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
AUDIT_V1_1 = ROOT / "experiments/density_af_measurement_audit_v1_1"
CLOSEOUT_DIR = AUDIT_V1_1 / "closeout"
CLOSEOUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
sys.path.insert(0, str(AUDIT_V1_1))
from density_fast import exact_density
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")
sust_mod = import_module("01_correct_sustained_termination")
butk_mod = import_module("02_exact_butkuviene_aggregation")

CONV_COLS = iso_mod.CONV_COLS
SEED = 2027
N_BOOT = 1000


def get_rhythm_at_t(grp_df: pd.DataFrame, t: float) -> str:
    """Return actual annotated rhythm in rhythm_intervals at timestamp t (half-open [start, end))."""
    m = (grp_df["start_sec"].values <= t + 1e-9) & (grp_df["end_sec"].values > t + 1e-9)
    if m.any():
        return str(grp_df["rhythm"].values[np.where(m)[0][0]])
    return "OUT_OF_BOUNDS"


def get_adjacent_post_offset_rhythm(grp_df: pd.DataFrame, offset_t: float) -> str:
    """Return immediately adjacent rhythm starting at or right after offset_t."""
    starts = grp_df["start_sec"].values
    ends = grp_df["end_sec"].values
    rhy = grp_df["rhythm"].values
    # Find first interval with end_sec > offset_t + 1e-6 (or start_sec >= offset_t - 1e-6)
    idx = np.where(starts >= offset_t - 1e-6)[0]
    if len(idx) > 0:
        return str(rhy[idx[0]])
    return "RECORD_END"


def run_endpoint_and_landmark_validity(ri: pd.DataFrame, runs_g0: pd.DataFrame, pe: pd.DataFrame):
    print("\n--- 2. Primary (618) & Sustained-Spell Landmark/Endpoint Validity ---")
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}

    # 2a. Primary 618 episodes
    prim_rows = []
    for _, r in pe.iterrows():
        grp = ri_by_rec[(r["cohort"], r["record"])]
        lm_t = float(r["onset_sec"]) + 360.0
        rhy_lm = get_rhythm_at_t(grp, lm_t)
        adj_post = get_adjacent_post_offset_rhythm(grp, float(r["offset_sec"]))
        prim_rows.append({
            "index_episode_id": f"{r['cohort']}:{r['record']}:{r['run_id']}",
            "cohort": r["cohort"], "record": r["record"], "patient": r["patient"],
            "onset_sec": float(r["onset_sec"]), "landmark_sec": lm_t,
            "rhythm_at_landmark": rhy_lm,
            "orig_offset_sec": float(r["offset_sec"]),
            "qualifying_sustained_offset_sec": float(r["offset_sec"]),
            "confirmation_time_sec": float(r["offset_sec"]),
            "adjacent_post_offset_rhythm": adj_post,
            "outcome_avail_sec": float(r["offset_sec"]),
            "terminated": bool(r["terminated"]),
            "invalid_unknown_after_offset": bool(r["terminated"]) and (adj_post == "unknown"),
            "invalid_nonaf_at_landmark": rhy_lm != "AF",
        })
    prim_df = pd.DataFrame(prim_rows)
    prim_df.to_csv(CLOSEOUT_DIR / "primary_618_endpoint_validity.csv", index=False)

    n_unk_term = int(prim_df["invalid_unknown_after_offset"].sum())
    n_nonaf_lm = int(prim_df["invalid_nonaf_at_landmark"].sum())
    print(f"Primary 618: rhythm_at_landmark counts = {prim_df['rhythm_at_landmark'].value_counts().to_dict()}")
    print(f"Primary 618: adjacent_post_offset_rhythm (terminated=True) = {prim_df[prim_df['terminated']]['adjacent_post_offset_rhythm'].value_counts().to_dict()}")
    print(f"Primary 618: invalid_unknown_after_offset = {n_unk_term}, invalid_nonaf_at_landmark = {n_nonaf_lm}")

    summary_rows = [{
        "population": "primary_618", "n_episodes": len(prim_df),
        "n_rhythm_at_landmark_AF": int((prim_df["rhythm_at_landmark"] == "AF").sum()),
        "n_rhythm_at_landmark_nonAF": int((prim_df["rhythm_at_landmark"] == "nonAF").sum()),
        "n_rhythm_at_landmark_unknown": int((prim_df["rhythm_at_landmark"] == "unknown").sum()),
        "n_terminated": int(prim_df["terminated"].sum()),
        "n_terminated_adj_unknown": n_unk_term,
    }]

    # 2b. Corrected sustained spells (30s, 60s, 300s)
    sust_all = []
    for min_nonaf in [30.0, 60.0, 300.0]:
        sp = sust_mod.build_nonoverlapping_sustained_spells(ri, min_nonaf_term_sec=min_nonaf)
        for idx_r, r in sp.iterrows():
            grp = ri_by_rec[(r["cohort"], r["record"])]
            lm_t = float(r["onset_sec"]) + 360.0
            rhy_lm = get_rhythm_at_t(grp, lm_t)
            adj_post = get_adjacent_post_offset_rhythm(grp, float(r["offset_sec"]))
            sust_all.append({
                "min_nonaf_term_sec": min_nonaf,
                "index_episode_id": f"{r['cohort']}:{r['record']}:{idx_r}",
                "cohort": r["cohort"], "record": r["record"], "patient": r["patient"],
                "onset_sec": float(r["onset_sec"]), "landmark_sec": lm_t,
                "rhythm_at_landmark": rhy_lm,
                "orig_offset_sec": float(r["offset_sec"]),
                "qualifying_sustained_offset_sec": float(r["offset_sec"]),
                "confirmation_time_sec": float(r["confirmation_time_sec"]),
                "adjacent_post_offset_rhythm": adj_post,
                "outcome_avail_sec": float(r["confirmation_time_sec"]),
                "terminated": bool(r["terminated"]),
            })
        sub_s = [x for x in sust_all if x["min_nonaf_term_sec"] == min_nonaf]
        df_sub = pd.DataFrame(sub_s)
        summary_rows.append({
            "population": f"sustained_spell_{int(min_nonaf)}s", "n_episodes": len(df_sub),
            "n_rhythm_at_landmark_AF": int((df_sub["rhythm_at_landmark"] == "AF").sum()),
            "n_rhythm_at_landmark_nonAF": int((df_sub["rhythm_at_landmark"] == "nonAF").sum()),
            "n_rhythm_at_landmark_unknown": int((df_sub["rhythm_at_landmark"] == "unknown").sum()),
            "n_terminated": int(df_sub["terminated"].sum()),
            "n_terminated_adj_unknown": int(((df_sub["terminated"]) & (df_sub["adjacent_post_offset_rhythm"] == "unknown")).sum()),
        })
        print(f"Sustained {int(min_nonaf):3d}s ({len(df_sub)} spells): landmark AF={summary_rows[-1]['n_rhythm_at_landmark_AF']}, "
              f"nonAF={summary_rows[-1]['n_rhythm_at_landmark_nonAF']}, term_adj_unk={summary_rows[-1]['n_terminated_adj_unknown']}")

    pd.DataFrame(sust_all).to_csv(CLOSEOUT_DIR / "sustained_spells_endpoint_validity.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(CLOSEOUT_DIR / "endpoint_validity_summary.csv", index=False)
    return prim_df


def run_timescale_raw_vs_harmonized(ri: pd.DataFrame, runs_g0: pd.DataFrame):
    print("\n--- 3. Final Timescale Verification on Identical 261 Episodes / 61 Patients ---")
    # Load Pop C keys from V1.1 identical_target_lookback_sensitivity
    k6 = runs_g0[(~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0)].copy().reset_index(drop=True)
    k6["patient_full"] = k6["cohort"] + ":" + k6["patient"]
    k6["rem_sec"] = k6["dur_sec"] - 360.0
    k6["terminated"] = (~k6["boundary_censored_end"]).astype(int)

    # Index raw AF & unknown from ri, AND harmonized AF from runs_g0
    raw_clips = {}
    for (coh, rec), g in ri.groupby(["cohort", "record"], sort=False):
        af = g[g["rhythm"] == "AF"]
        unk = g[g["rhythm"] == "unknown"]
        raw_clips[(coh, rec)] = {
            "af": list(zip(af["start_sec"].values, af["end_sec"].values)),
            "unk": list(zip(unk["start_sec"].values, unk["end_sec"].values)),
        }
    harm_clips = {}
    for (coh, rec), g in runs_g0.groupby(["cohort", "record"], sort=False):
        harm_clips[(coh, rec)] = list(zip(g["onset_sec"].values, g["offset_sec"].values))

    def window_features(row, L_sec: float, source: str):
        ep_s = float(row["onset_sec"])
        ws = ep_s - L_sec
        rc = raw_clips[(row["cohort"], row["record"])]
        pre_unk = max(0.0, -ws)
        ws_rec = max(0.0, ws)
        unk_sec = pre_unk + sum(min(ue, ep_s) - max(us, ws_rec) for us, ue in rc["unk"] if ue > ws_rec and us < ep_s)
        af_src = rc["af"] if source == "raw_occupancy" else harm_clips[(row["cohort"], row["record"])]
        clips = [(max(a, ws_rec) - ws, min(b, ep_s) - ws) for a, b in af_src if b > ws_rec and a < ep_s]
        clips = [(a, b) for a, b in clips if b > a]
        af_sec = sum(b - a for a, b in clips)
        burd = af_sec / L_sec
        dens = exact_density(clips, L_sec) if (unk_sec <= 1e-9 and 0.0 < burd < 1.0 - 1e-12) else np.nan
        longest_share = (max((b - a for a, b in clips), default=0.0) / af_sec) if af_sec > 0 else 0.0
        last_end = max((b for _, b in clips), default=np.nan)
        recency = (L_sec - last_end) if not np.isnan(last_end) else L_sec
        return {
            "cov_ok": (unk_sec <= 1e-9), "burden": burd, "density": dens,
            "log_runs": float(np.log1p(len(clips))), "longest_share": longest_share,
            "log_recency": float(np.log1p(recency)), "log_prev_gap": float(np.log1p(max(0.0, row["prev_gap_sec"]))),
        }

    lookbacks = [(0.5, "30m"), (1.0, "1h"), (3.0, "3h"), (6.0, "6h"), (12.0, "12h")]
    raw_tbls, harm_tbls = {}, {}
    mask_pop_c = np.ones(len(k6), dtype=bool)
    for L_h, lbl in lookbacks:
        r_df = pd.concat([k6[["cohort", "record", "patient_full", "run_id", "onset_sec", "rem_sec", "terminated"]].rename(columns={"patient_full": "patient"}),
                          pd.DataFrame([window_features(r, L_h * 3600.0, "raw_occupancy") for _, r in k6.iterrows()])], axis=1)
        h_df = pd.concat([k6[["cohort", "record", "patient_full", "run_id", "onset_sec", "rem_sec", "terminated"]].rename(columns={"patient_full": "patient"}),
                          pd.DataFrame([window_features(r, L_h * 3600.0, "harmonized_runs") for _, r in k6.iterrows()])], axis=1)
        raw_tbls[lbl], harm_tbls[lbl] = r_df, h_df
        mask_pop_c = mask_pop_c & r_df["cov_ok"] & r_df["density"].notna()

    print(f"Pop C mask count: {int(mask_pop_c.sum())} episodes, {k6.loc[mask_pop_c, 'patient_full'].nunique()} patients")

    def fit_cox(d, extra=None):
        if len(d) < 20 or d["terminated"].sum() < 5 or d["patient"].nunique() < 5:
            return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d["terminated"].sum()),
                    "hr_w": np.nan, "ci_w": "", "p_w": np.nan, "hr_b": np.nan, "ci_b": "", "p_b": np.nan, "log_hr_w": np.nan}
        pt = d.groupby("patient")[["density", "burden"]].transform("mean")
        X_l = [np.column_stack([(d["density"] - pt["density"]) * 10.0, pt["density"] * 10.0,
                                (d["burden"] - pt["burden"]) * 10.0, pt["burden"] * 10.0])]
        if extra:
            X_l.append(d[extra].values)
        X = np.hstack(X_l)
        try:
            res = PHReg(d["rem_sec"].values, X, status=d["terminated"].values, strata=d["cohort"].values, ties="efron").fit(groups=d["patient"].values)
            b, cov = res.params, res.cov_params()
            sw, sb = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
            return {
                "n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d["terminated"].sum()),
                "hr_w": float(np.exp(b[0])), "ci_w": f"[{np.exp(b[0]-1.96*sw):.3f}, {np.exp(b[0]+1.96*sw):.3f}]",
                "p_w": float(2 * norm.sf(abs(b[0] / sw))) if sw > 0 else np.nan,
                "hr_b": float(np.exp(b[1])), "ci_b": f"[{np.exp(b[1]-1.96*sb):.3f}, {np.exp(b[1]+1.96*sb):.3f}]",
                "p_b": float(2 * norm.sf(abs(b[1] / sb))) if sb > 0 else np.nan,
                "log_hr_w": float(b[0]),
            }
        except Exception:
            return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d["terminated"].sum()),
                    "hr_w": np.nan, "ci_w": "", "p_w": np.nan, "hr_b": np.nan, "ci_b": "", "p_b": np.nan, "log_hr_w": np.nan}

    extra_cols = ["log_runs", "longest_share", "log_recency", "log_prev_gap"]
    ts_rows = []
    for src_name, tbl_dict in [("raw_occupancy", raw_tbls), ("harmonized_runs", harm_tbls)]:
        for _, lbl in lookbacks:
            sub = tbl_dict[lbl][mask_pop_c & tbl_dict[lbl]["density"].notna()].copy()
            c_all = fit_cox(sub)
            c_adj = fit_cox(sub, extra=extra_cols)
            c_ltaf = fit_cox(sub[sub["cohort"] == "LTAFDB"])
            c_non = fit_cox(sub[sub["cohort"] != "LTAFDB"])
            ts_rows.append({
                "exposure_source": src_name, "lookback": lbl,
                "n_ep": c_all["n_ep"], "n_pt": c_all["n_pt"], "n_ev": c_all["n_ev"],
                "hr_w": c_all["hr_w"], "ci_w": c_all["ci_w"], "p_w": c_all["p_w"],
                "hr_b": c_all["hr_b"], "ci_b": c_all["ci_b"], "p_b": c_all["p_b"],
                "conv_adj_hr_w": c_adj["hr_w"], "conv_adj_ci_w": c_adj["ci_w"], "conv_adj_p_w": c_adj["p_w"],
                "ltaf_n": c_ltaf["n_ep"], "ltaf_hr_w": c_ltaf["hr_w"], "ltaf_ci_w": c_ltaf["ci_w"],
                "nonltaf_n": c_non["n_ep"], "nonltaf_hr_w": c_non["hr_w"], "nonltaf_ci_w": c_non["ci_w"],
            })

        # Paired patient-bootstrap for 1h vs 6h and 1h vs 12h (burden-adj AND conv-adj)
        s1 = tbl_dict["1h"][mask_pop_c].reset_index(drop=True)
        s6 = tbl_dict["6h"][mask_pop_c].reset_index(drop=True)
        s12 = tbl_dict["12h"][mask_pop_c].reset_index(drop=True)
        # Keep rows where all 3 are defined
        ok_m = s1["density"].notna() & s6["density"].notna() & s12["density"].notna()
        s1, s6, s12 = s1[ok_m].reset_index(drop=True), s6[ok_m].reset_index(drop=True), s12[ok_m].reset_index(drop=True)
        obs_1_b = fit_cox(s1)["log_hr_w"]
        obs_6_b = fit_cox(s6)["log_hr_w"]
        obs_12_b = fit_cox(s12)["log_hr_w"]
        obs_1_c = fit_cox(s1, extra=extra_cols)["log_hr_w"]
        obs_6_c = fit_cox(s6, extra=extra_cols)["log_hr_w"]
        obs_12_c = fit_cox(s12, extra=extra_cols)["log_hr_w"]

        pts = s1["patient"].unique()
        pt_idx = {p: np.where(s1["patient"].values == p)[0] for p in pts}
        rng = np.random.default_rng(SEED)
        b_6v1_b, b_12v1_b, b_6v1_c, b_12v1_c = [], [], [], []
        for _ in range(N_BOOT):
            b_pts = rng.choice(pts, size=len(pts), replace=True)
            bi = np.concatenate([pt_idx[p] for p in b_pts])
            pids = np.concatenate([np.full(len(pt_idx[p]), k) for k, p in enumerate(b_pts)])
            def b_fit(tbl, use_extra):
                d = tbl.iloc[bi].copy()
                d["b_pt"] = pids
                pt = d.groupby("b_pt")[["density", "burden"]].transform("mean")
                Xl = [np.column_stack([(d["density"] - pt["density"]) * 10.0, pt["density"] * 10.0,
                                       (d["burden"] - pt["burden"]) * 10.0, pt["burden"] * 10.0])]
                if use_extra:
                    Xl.append(d[extra_cols].values)
                X = np.hstack(Xl)
                if np.std(X[:, 0]) < 1e-8:
                    return np.nan
                try:
                    return float(PHReg(d["rem_sec"].values, X, status=d["terminated"].values, strata=d["cohort"].values, ties="efron").fit().params[0])
                except Exception:
                    return np.nan
            v1b, v6b, v12b = b_fit(s1, False), b_fit(s6, False), b_fit(s12, False)
            v1c, v6c, v12c = b_fit(s1, True), b_fit(s6, True), b_fit(s12, True)
            if np.isfinite(v1b) and np.isfinite(v6b): b_6v1_b.append(v6b - v1b)
            if np.isfinite(v1b) and np.isfinite(v12b): b_12v1_b.append(v12b - v1b)
            if np.isfinite(v1c) and np.isfinite(v6c): b_6v1_c.append(v6c - v1c)
            if np.isfinite(v1c) and np.isfinite(v12c): b_12v1_c.append(v12c - v1c)

        print(f"[{src_name}] Obs vs Boot contrasts (N={len(s1)}):")
        print(f"  Burden-adj 6h-1h:  obs={obs_6_b-obs_1_b:+.4f}, boot_mean={np.mean(b_6v1_b):+.4f} [{np.percentile(b_6v1_b,2.5):+.4f}, {np.percentile(b_6v1_b,97.5):+.4f}], n_ok={len(b_6v1_b)}/{N_BOOT}")
        print(f"  Burden-adj 12h-1h: obs={obs_12_b-obs_1_b:+.4f}, boot_mean={np.mean(b_12v1_b):+.4f} [{np.percentile(b_12v1_b,2.5):+.4f}, {np.percentile(b_12v1_b,97.5):+.4f}], n_ok={len(b_12v1_b)}/{N_BOOT}")
        print(f"  Conv-adj   6h-1h:  obs={obs_6_c-obs_1_c:+.4f}, boot_mean={np.mean(b_6v1_c):+.4f} [{np.percentile(b_6v1_c,2.5):+.4f}, {np.percentile(b_6v1_c,97.5):+.4f}], n_ok={len(b_6v1_c)}/{N_BOOT}")
        print(f"  Conv-adj   12h-1h: obs={obs_12_c-obs_1_c:+.4f}, boot_mean={np.mean(b_12v1_c):+.4f} [{np.percentile(b_12v1_c,2.5):+.4f}, {np.percentile(b_12v1_c,97.5):+.4f}], n_ok={len(b_12v1_c)}/{N_BOOT}")

    pd.DataFrame(ts_rows).to_csv(CLOSEOUT_DIR / "timescale_raw_vs_harmonized_261.csv", index=False)


def run_housekeeping(ri: pd.DataFrame, pe: pd.DataFrame):
    print("\n--- 4. Butkuviene Grid Convergence & Optimizer Gradient Diagnostics ---")
    # 4a. Butkuviene grid convergence on 50 representative defined-density histories
    rec_af = {(c, r): list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
              for (c, r), g in ri.groupby(["cohort", "record"], sort=False)}
    sub50 = pe[pe["w6h_density"].notna()].iloc[::9].head(50)
    grid_vals = {ng: [] for ng in [201, 401, 801, 1601]}
    for _, r in sub50.iterrows():
        ws, we = float(r["onset_sec"]) - 21600.0, float(r["onset_sec"])
        clips = [(max(a, ws) - ws, min(b, we) - ws) for a, b in rec_af[(r["cohort"], r["record"])] if b > ws and a < we]
        clips = [(a, b) for a, b in clips if b > a]
        for ng in [201, 401, 801, 1601]:
            grid_vals[ng].append(butk_mod.butkuviene_time_aggregation(clips, 21600.0, n_grid=ng))
    conv_rows = []
    ref = np.array(grid_vals[1601])
    for ng in [201, 401, 801, 1601]:
        arr = np.array(grid_vals[ng])
        diff = np.abs(arr - ref)
        conv_rows.append({"n_grid": ng, "max_abs_diff_vs_1601": float(np.max(diff)), "median_abs_diff_vs_1601": float(np.median(diff))})
    pd.DataFrame(conv_rows).to_csv(CLOSEOUT_DIR / "butkuviene_grid_convergence.csv", index=False)
    print("Butkuviene grid convergence vs n_grid=1601:", conv_rows)

    # 4b. Optimizer gradient diagnostics for primary Ordinary PE & Gamma Frailty PE
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_all = sc.fit_transform(imp.fit_transform(pe[CONV_COLS]))
    d_all, lb_all = gf_mod.compute_bin_exposure_matrix(pe["remaining_sec"].to_numpy(float), pe["terminated"].to_numpy(int))
    ev_all = pe["terminated"].to_numpy(int)
    pt_codes, pt_u = pd.factorize(pe["patient"])
    B, P = d_all.shape[1], X_all.shape[1]

    def nll_ord(params):
        g, b = params[:B], params[B:]
        eta = np.clip(X_all @ b, -15.0, 15.0)
        Lam = np.exp(eta) * (d_all @ np.exp(np.clip(g, -12.0, 8.0)))
        return -float(np.sum(ev_all * (g[lb_all] + eta) - Lam)) + 1e-2 * float(np.sum(b ** 2)) + 1e-3 * float(np.sum((g - np.mean(g)) ** 2))

    def nll_gf(params):
        g, b = params[:B], params[B : B + P]
        a = float(np.exp(np.clip(params[B + P], -3.0, 5.0)))
        eta = np.clip(X_all @ b, -15.0, 15.0)
        Lam = np.exp(eta) * (d_all @ np.exp(np.clip(g, -12.0, 8.0)))
        se = np.bincount(pt_codes, weights=ev_all, minlength=len(pt_u))
        sl = np.bincount(pt_codes, weights=Lam, minlength=len(pt_u))
        ll = float(np.sum(ev_all * (g[lb_all] + eta))) + float(np.sum(a * np.log(a) - special.gammaln(a) + special.gammaln(a + se) - (a + se) * np.log(a + sl)))
        return -ll + 1e-2 * float(np.sum(b ** 2)) + 1e-3 * float(np.sum((g - np.mean(g)) ** 2))

    r_ord = optimize.minimize(nll_ord, np.zeros(B + P), method="L-BFGS-B", options={"maxiter": 400})
    init_gf = np.zeros(B + P + 1); init_gf[B + P] = 0.5
    r_gf = optimize.minimize(nll_gf, init_gf, method="L-BFGS-B", options={"maxiter": 400})
    diag = pd.DataFrame([
        {"model": "Ordinary_PE_618", "success": bool(r_ord.success), "nll": float(r_ord.fun), "max_abs_grad": float(np.max(np.abs(r_ord.jac))), "nit": int(r_ord.nit)},
        {"model": "Gamma_Frailty_PE_618", "success": bool(r_gf.success), "nll": float(r_gf.fun), "max_abs_grad": float(np.max(np.abs(r_gf.jac))), "nit": int(r_gf.nit)},
    ])
    diag.to_csv(CLOSEOUT_DIR / "optimizer_and_ci_diagnostics.csv", index=False)
    print("Optimizer diagnostics:\n", diag.to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet")

    # 1. Canonical provenance & 620 vs 618 check
    k6 = runs_g0[(~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0)]
    ge6h = k6[k6["onset_sec"] >= 21600.0 - 1e-9]
    print(f"runs_g0 >6m known-onset: {len(k6)}, onset >= 21600s: {len(ge6h)}, pe: {len(pe)}")

    run_endpoint_and_landmark_validity(ri, runs_g0, pe)
    run_timescale_raw_vs_harmonized(ri, runs_g0)
    run_housekeeping(ri, pe)


if __name__ == "__main__":
    main()
