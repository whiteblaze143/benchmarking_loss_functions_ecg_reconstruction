#!/home/mithunmanivannan/.venv/bin/python3
"""
V1.1 P0: Sustained-Termination Leakage Audit, Synthetic Regression Test,
and Corrected Non-Overlapping Sustained-Spell Predictions.
Outputs in experiments/density_af_measurement_audit_v1_1/:
  - sustained_outcome_leakage_ledger.csv
  - sustained_outcome_corrected_predictions.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit_v1_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
from density_fast import exact_density
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")

CONV_COLS = iso_mod.CONV_COLS
SEED = 2027
N_BOOT = 1000


def compute_ipcw_split(rem_sec: np.ndarray, terminated: np.ndarray, horizon: float = 3600.0):
    """Fit censoring KM on the provided split only (no train/test leakage)."""
    t = np.minimum(rem_sec, horizon)
    e = terminated.astype(bool)
    c_ev = (~e) & (rem_sec < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (rem_sec <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(t))])
    if (w > 0).sum() > 0:
        w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w


def ipcw_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    return float(np.average((y[m] - p[m]) ** 2, weights=w[m]))


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    if len(np.unique(y[m])) < 2:
        return np.nan
    return float(roc_auc_score(y[m], p[m], sample_weight=w[m]))


def build_buggy_sustained_for_audit(ri: pd.DataFrame, min_nonaf_term_sec: float):
    """Reproduce the V1.0 buggy sustained builder and record exact confirmation/exposure timestamps."""
    rows = []
    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        starts, ends, rhy = grp["start_sec"].values, grp["end_sec"].values, grp["rhythm"].values
        af_idx = np.where(rhy == "AF")[0]
        if len(af_idx) == 0:
            continue
        runs = []
        cs, ce, fi, li = float(starts[af_idx[0]]), float(ends[af_idx[0]]), int(af_idx[0]), int(af_idx[0])
        for k in range(1, len(af_idx)):
            pi, ni = int(af_idx[k - 1]), int(af_idx[k])
            if ("unknown" not in rhy[pi + 1 : ni]) and (starts[ni] - ends[pi] <= 0.0 + 1e-9):
                ce = float(ends[ni])
                li = ni
            else:
                runs.append((cs, ce, fi, li))
                cs, ce, fi, li = float(starts[ni]), float(ends[ni]), ni, ni
        runs.append((cs, ce, fi, li))

        for ep_s, ep_e, fi, li in runs:
            known_on = (fi > 0) and (rhy[fi - 1] == "nonAF")
            if not known_on or ep_s < 21600.0 - 1e-9 or (ep_e - ep_s) <= 360.0:
                continue
            lm_t = ep_s + 360.0
            term_flag = False
            qual_offset = ends[-1]
            conf_time = ends[-1]
            idx = fi
            while idx < len(grp):
                if rhy[idx] == "unknown":
                    term_flag = False
                    qual_offset = float(starts[idx])
                    conf_time = float(starts[idx])
                    break
                if rhy[idx] == "nonAF" and ends[idx] > lm_t:
                    ns = max(starts[idx], lm_t)
                    j = idx
                    while j < len(grp) and rhy[j] == "nonAF":
                        j += 1
                    ne = ends[j - 1]
                    if ne - ns >= min_nonaf_term_sec - 1e-9:
                        term_flag = True
                        qual_offset = float(ns)
                        conf_time = float(ns + min_nonaf_term_sec)
                        break
                    elif j >= len(grp) or rhy[j] == "unknown":
                        term_flag = False
                        qual_offset = float(ne)
                        conf_time = float(ne)
                        break
                    else:
                        idx = j
                        continue
                idx += 1
            rows.append({
                "cohort": cohort, "record": record, "patient": f"{cohort}:{patient}",
                "onset_sec": ep_s, "stored_offset_sec": ep_e,
                "qualifying_offset_sec": qual_offset,
                "confirmation_time_sec": conf_time,
                "exposure_start_sec": lm_t,
                "exposure_end_sec": qual_offset,
                "terminated": term_flag,
            })
    return pd.DataFrame(rows)


def audit_leakage(ri: pd.DataFrame):
    ledger_rows = []
    for min_nonaf in [30.0, 60.0, 300.0]:
        df = build_buggy_sustained_for_audit(ri, min_nonaf)
        affected_targets = set()
        affected_patients = set()
        n_leaked_events = 0
        n_leaked_exposures = 0
        n_dup_shared_events = 0
        cohort_counts = {c: 0 for c in df["cohort"].unique()}

        for (coh, rec), g in df.groupby(["cohort", "record"]):
            gs = g.sort_values("onset_sec").reset_index(drop=True)
            for j in range(len(gs)):
                cur_on = gs.loc[j, "onset_sec"]
                seen_qual_offsets = set()
                target_hit = False
                for l in range(j):
                    if gs.loc[l, "stored_offset_sec"] <= cur_on + 1e-6:
                        leaked_ev = bool(gs.loc[l, "terminated"]) and (gs.loc[l, "confirmation_time_sec"] > cur_on + 1e-6)
                        leaked_exp = gs.loc[l, "exposure_end_sec"] > cur_on + 1e-6
                        dup_ev = bool(gs.loc[l, "terminated"]) and (gs.loc[l, "qualifying_offset_sec"] in seen_qual_offsets)
                        if gs.loc[l, "terminated"]:
                            seen_qual_offsets.add(gs.loc[l, "qualifying_offset_sec"])
                        if leaked_ev:
                            n_leaked_events += 1
                        if leaked_exp:
                            n_leaked_exposures += 1
                        if dup_ev:
                            n_dup_shared_events += 1
                        if leaked_ev or leaked_exp or dup_ev:
                            target_hit = True
                if target_hit:
                    affected_targets.add((coh, rec, float(cur_on)))
                    affected_patients.add(gs.loc[j, "patient"])
                    cohort_counts[coh] += 1

        ledger_rows.append({
            "min_nonaf_term_sec": min_nonaf,
            "n_buggy_episodes": len(df),
            "n_affected_target_episodes": len(affected_targets),
            "n_affected_patients": len(affected_patients),
            "n_leaked_prior_events": n_leaked_events,
            "n_leaked_prior_exposures": n_leaked_exposures,
            "n_duplicate_shared_terminations": n_dup_shared_events,
            "affected_IRIDIA": cohort_counts.get("IRIDIA", 0),
            "affected_SHDB": cohort_counts.get("SHDB", 0),
            "affected_LTAFDB": cohort_counts.get("LTAFDB", 0),
        })
        print(f"Leakage audit min_nonaf={min_nonaf:3.0f}s: {len(affected_targets)}/{len(df)} targets affected "
              f"({len(affected_patients)} pts), leaked_ev={n_leaked_events}, leaked_exp={n_leaked_exposures}, dup_ev={n_dup_shared_events}")
    pd.DataFrame(ledger_rows).to_csv(OUT_DIR / "sustained_outcome_leakage_ledger.csv", index=False)


def build_nonoverlapping_sustained_spells(ri: pd.DataFrame, min_nonaf_term_sec: float, landmark_sec: float = 360.0):
    """
    Build strictly non-overlapping sustained AF spells:
    A spell starts at a known-onset AF interval (preceded by nonAF) and continues across
    any nonAF gaps < min_nonaf_term_sec until a nonAF run >= min_nonaf_term_sec begins
    (terminated=True, offset=ns, confirmation=ns+min_nonaf_term_sec) or censoring (unknown/end).
    Ensures confirmation_time_sec <= next spell's onset_sec (zero temporal leakage).
    """
    rows = []
    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        starts, ends, rhy = grp["start_sec"].values, grp["end_sec"].values, grp["rhythm"].values
        n = len(grp)

        af_clips_all = list(zip(starts[rhy == "AF"], ends[rhy == "AF"]))
        unk_clips_all = list(zip(starts[rhy == "unknown"], ends[rhy == "unknown"]))

        spells = []
        i = 0
        while i < n:
            if rhy[i] == "AF":
                known_on = (i > 0) and (rhy[i - 1] == "nonAF")
                sp_start = float(starts[i])
                # Walk forward until nonAF >= min_nonaf_term_sec or unknown/end
                j = i + 1
                term_flag = False
                sp_end = float(ends[i])
                conf_t = float(ends[i])
                while j < n:
                    if rhy[j] == "unknown":
                        term_flag = False
                        sp_end = float(starts[j])
                        conf_t = float(starts[j])
                        break
                    if rhy[j] == "nonAF":
                        ns = float(starts[j])
                        k = j
                        while k < n and rhy[k] == "nonAF":
                            k += 1
                        ne = float(ends[k - 1])
                        if ne - ns >= min_nonaf_term_sec - 1e-9:
                            term_flag = True
                            sp_end = ns
                            conf_t = ns + min_nonaf_term_sec
                            j = k
                            break
                        elif k >= n or rhy[k] == "unknown":
                            term_flag = False
                            sp_end = ne
                            conf_t = ne
                            j = k
                            break
                        else:
                            # Short nonAF < min_nonaf_term_sec followed by AF: spell continues
                            j = k
                            continue
                    else:
                        sp_end = float(ends[j])
                        j += 1
                else:
                    sp_end = float(ends[-1])
                    conf_t = float(ends[-1])
                spells.append((sp_start, sp_end, conf_t, known_on, term_flag))
                i = j
            else:
                i += 1

        # Verify strictly non-overlapping & causal confirmation
        for idx_s in range(1, len(spells)):
            assert spells[idx_s - 1][2] <= spells[idx_s][0] + 1e-9, "Overlapping spell or future confirmation!"

        prior_def_dens = []
        n_prior_ep = 0
        for sp_s, sp_e, conf_t, known_on, term_flag in spells:
            if not known_on or sp_s < 21600.0 - 1e-9 or (sp_e - sp_s) <= landmark_sec:
                if known_on:
                    n_prior_ep += 1
                continue
            rem_sec = sp_e - (sp_s + landmark_sec)
            ws = sp_s - 21600.0
            unk_6h = sum(min(ue, sp_s) - max(us, ws) for us, ue in unk_clips_all if ue > ws and us < sp_s)
            known_6h = max(1.0, 21600.0 - unk_6h)
            clips = [(max(cs0, ws) - ws, min(ce0, sp_s) - ws) for cs0, ce0 in af_clips_all if ce0 > ws and cs0 < sp_s]
            clips = [(a, b) for a, b in clips if b > a]
            af_6h = sum(b - a for a, b in clips)
            burd = af_6h / known_6h
            dens = exact_density(clips, 21600.0) if (unk_6h <= 1e-9 and 0.0 < burd < 1.0) else np.nan
            dens_fill = 0.0 if burd == 0.0 else (1.0 if burd >= 1.0 else (dens if not np.isnan(dens) else 0.5))
            longest_6h = max((b - a for a, b in clips), default=0.0)
            longest_share = longest_6h / af_6h if af_6h > 0 else 0.0
            last_end = max((b for _, b in clips), default=np.nan)
            recency = (21600.0 - last_end) if not np.isnan(last_end) else 21600.0
            last_dur = max((b - a for a, b in clips if b == last_end), default=0.0) if not np.isnan(last_end) else 0.0
            hist_m_d = float(np.mean(prior_def_dens)) if prior_def_dens else np.nan

            rows.append({
                "cohort": cohort, "record": record, "patient": f"{cohort}:{patient}",
                "onset_sec": sp_s, "offset_sec": sp_e, "confirmation_time_sec": conf_t,
                "remaining_sec": max(1.0, rem_sec), "terminated": term_flag,
                "event_60m": int(term_flag and rem_sec <= 3600.0),
                "w6h_burden": burd, "w6h_zero": float(af_6h == 0.0),
                "w6h_log_runs": float(np.log1p(len(clips))),
                "w6h_log_recency": float(np.log1p(recency)),
                "w6h_longest_share_fill": longest_share,
                "log_exact_last_dur": float(np.log1p(last_dur)),
                "has_prior_af": float(n_prior_ep > 0),
                "w6h_density": dens, "w6h_density_fill": dens_fill,
                "hist_mean_density": hist_m_d,
                "n_prior_defined_dens": len(prior_def_dens),
            })
            if not np.isnan(dens):
                prior_def_dens.append(dens)
            n_prior_ep += 1

    return pd.DataFrame(rows)


def synthetic_regression_test():
    """Verify two AF episodes separated by 10s gap with sustained term after episode 2."""
    syn = pd.DataFrame([
        {"cohort": "SYN", "record": "r0", "patient": "p0", "start_sec": 0.0, "end_sec": 100.0, "rhythm": "nonAF"},
        {"cohort": "SYN", "record": "r0", "patient": "p0", "start_sec": 100.0, "end_sec": 500.0, "rhythm": "AF"},
        {"cohort": "SYN", "record": "r0", "patient": "p0", "start_sec": 500.0, "end_sec": 510.0, "rhythm": "nonAF"},
        {"cohort": "SYN", "record": "r0", "patient": "p0", "start_sec": 510.0, "end_sec": 1000.0, "rhythm": "AF"},
        {"cohort": "SYN", "record": "r0", "patient": "p0", "start_sec": 1000.0, "end_sec": 1400.0, "rhythm": "nonAF"},
    ])
    sp = build_nonoverlapping_sustained_spells(syn, min_nonaf_term_sec=60.0, landmark_sec=360.0)
    assert len(sp) == 0, "Expected 0 rows because onset < 21600s, checking spell structure directly"
    # Shift by +21600s to test full spell output
    syn["start_sec"] += 21600.0
    syn["end_sec"] += 21600.0
    sp2 = build_nonoverlapping_sustained_spells(syn, min_nonaf_term_sec=60.0, landmark_sec=360.0)
    assert len(sp2) == 1, f"Expected 1 non-overlapping spell, got {len(sp2)}"
    assert sp2.loc[0, "onset_sec"] == 21700.0
    assert sp2.loc[0, "offset_sec"] == 22600.0
    assert sp2.loc[0, "confirmation_time_sec"] == 22660.0
    assert sp2.loc[0, "terminated"] == True
    print("Synthetic regression test PASSED: 1 non-overlapping spell [21700, 22600), conf=22660, zero leakage.")


def evaluate_spells(df: pd.DataFrame, min_nonaf: float):
    df = df.reset_index(drop=True)
    df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    coh_levels = sorted(df["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "leave_one_cohort_out": [(np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0]) for c in coh_levels],
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
    }

    arms = {
        "ord": CONV_COLS,
        "bayes_post": CONV_COLS,
        "bayes_abs_dens": CONV_COLS + ["w6h_density_fill"],
        "bayes_rel_dens": CONV_COLS + ["rel_density_raw", "has_prior_def_dens"],
    }
    d_1h = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[b + 1]) - gf_mod.BIN_EDGES_H[b]) for b in range(len(gf_mod.BIN_EDGES_H) - 1)])

    out_rows = []
    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in coh_levels}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}

    for split_type, splits in split_configs.items():
        preds = {k: np.zeros(len(df)) for k in ["ord", "bayes_prior", "bayes_post", "bayes_abs_dens", "bayes_rel_dens"]}
        y_eval = np.zeros(len(df))
        w_eval = np.zeros(len(df))

        for tr_idx, te_idx in splits:
            # Held-out censoring estimator strictly on test fold (or global for 5fold eval)
            y_te, w_te = compute_ipcw_split(df["remaining_sec"].iloc[te_idx].to_numpy(float), df["terminated"].iloc[te_idx].to_numpy(bool))
            y_eval[te_idx] = y_te
            w_eval[te_idx] = w_te

            d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
            ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
            pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])

            for arm_name, cols in arms.items():
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
                X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
                X_all = np.zeros((len(df), len(cols)))
                X_all[tr_idx] = X_tr
                X_all[te_idx] = X_te

                if arm_name == "ord":
                    g_o, b_o = iso_mod.fit_ordinary_pe(d_tr, lb_tr, ev_tr, X_tr)
                    S_o = np.exp(-np.exp(np.clip(X_te @ b_o, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_o, -12.0, 8.0))))
                    preds["ord"][te_idx] = 1.0 - S_o
                else:
                    g_gf, b_gf, a_gf = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
                    # Strictly causal prior update (guaranteed conf_time <= onset_sec)
                    delta_s, _ = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
                    eta_s = np.clip(X_all @ b_gf, -15.0, 15.0)
                    Lam_s = np.exp(eta_s) * (delta_s @ np.exp(np.clip(g_gf, -12.0, 8.0)))
                    ev_s = df["terminated"].to_numpy(float)
                    Np = np.zeros(len(df))
                    Lp = np.zeros(len(df))
                    for _, grp in df.groupby(["cohort", "record"]):
                        gs = grp.sort_values("onset_sec")
                        idxs = gs.index.to_numpy()
                        ons = gs["onset_sec"].to_numpy(float)
                        confs = gs["confirmation_time_sec"].to_numpy(float)
                        for j in range(len(idxs)):
                            for l in range(j):
                                if confs[l] <= ons[j] + 1e-6:
                                    Np[idxs[j]] += ev_s[idxs[l]]
                                    Lp[idxs[j]] += Lam_s[idxs[l]]
                    eta_te = np.clip(X_te @ b_gf, -15.0, 15.0)
                    Lam_new = np.exp(eta_te) * float(d_1h @ np.exp(np.clip(g_gf, -12.0, 8.0)))
                    preds[arm_name][te_idx] = 1.0 - ((a_gf + Lp[te_idx]) / (a_gf + Lp[te_idx] + Lam_new)) ** (a_gf + Np[te_idx])
                    if arm_name == "bayes_post":
                        preds["bayes_prior"][te_idx] = 1.0 - (a_gf / (a_gf + Lam_new)) ** a_gf

        def metric_fn(p_arr):
            if split_type == "leave_one_cohort_out":
                return (
                    float(np.mean([weighted_auc(y_eval[df["cohort"] == c], p_arr[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels])),
                    float(np.mean([ipcw_brier(y_eval[df["cohort"] == c], p_arr[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels])),
                )
            return weighted_auc(y_eval, p_arr, w_eval), ipcw_brier(y_eval, p_arr, w_eval)

        ord_a, ord_b = metric_fn(preds["ord"])
        pri_a, pri_b = metric_fn(preds["bayes_prior"])
        pos_a, pos_b = metric_fn(preds["bayes_post"])
        abs_a, abs_b = metric_fn(preds["bayes_abs_dens"])
        rel_a, rel_b = metric_fn(preds["bayes_rel_dens"])

        # Paired patient-bootstrap CI for Bayes Post vs Ordinary PE
        d_aucs, d_brs = [], []
        for _ in range(N_BOOT):
            b_idx = []
            for c in coh_levels:
                pts = rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True)
                for p in pts:
                    b_idx.extend(pt_to_idx[p])
            b_idx = np.array(b_idx, dtype=int)
            if split_type == "leave_one_cohort_out":
                c_aucs, c_brs = [], []
                for c in coh_levels:
                    m_c = b_idx[df["cohort"].values[b_idx] == c]
                    if len(m_c) > 5 and len(np.unique(y_eval[m_c][w_eval[m_c] > 0])) == 2:
                        c_aucs.append(weighted_auc(y_eval[m_c], preds["bayes_post"][m_c], w_eval[m_c]) -
                                      weighted_auc(y_eval[m_c], preds["ord"][m_c], w_eval[m_c]))
                        c_brs.append(ipcw_brier(y_eval[m_c], preds["bayes_post"][m_c], w_eval[m_c]) -
                                     ipcw_brier(y_eval[m_c], preds["ord"][m_c], w_eval[m_c]))
                if len(c_aucs) == len(coh_levels):
                    d_aucs.append(np.mean(c_aucs))
                    d_brs.append(np.mean(c_brs))
            else:
                if len(np.unique(y_eval[b_idx][w_eval[b_idx] > 0])) == 2:
                    d_aucs.append(weighted_auc(y_eval[b_idx], preds["bayes_post"][b_idx], w_eval[b_idx]) -
                                  weighted_auc(y_eval[b_idx], preds["ord"][b_idx], w_eval[b_idx]))
                    d_brs.append(ipcw_brier(y_eval[b_idx], preds["bayes_post"][b_idx], w_eval[b_idx]) -
                                 ipcw_brier(y_eval[b_idx], preds["ord"][b_idx], w_eval[b_idx]))

        ci_a_lo, ci_a_hi = np.percentile(d_aucs, [2.5, 97.5]) if d_aucs else (np.nan, np.nan)
        ci_b_lo, ci_b_hi = np.percentile(d_brs, [2.5, 97.5]) if d_brs else (np.nan, np.nan)

        row = {
            "min_nonaf_term_sec": min_nonaf, "split_type": split_type,
            "n_spells": len(df), "n_patients": int(df["patient"].nunique()),
            "n_events_1h": int(df["event_60m"].sum()),
            "ord_auroc": ord_a, "ord_brier": ord_b,
            "bayes_prior_auroc": pri_a, "bayes_prior_brier": pri_b,
            "bayes_post_auroc": pos_a, "bayes_post_brier": pos_b,
            "delta_adapt_auroc": pos_a - ord_a, "ci95_d_auroc_lo": float(ci_a_lo), "ci95_d_auroc_hi": float(ci_a_hi),
            "delta_adapt_brier": pos_b - ord_b, "ci95_d_brier_lo": float(ci_b_lo), "ci95_d_brier_hi": float(ci_b_hi),
            "bayes_abs_dens_auroc": abs_a, "bayes_abs_dens_brier": abs_b,
            "bayes_rel_dens_auroc": rel_a, "bayes_rel_dens_brier": rel_b,
        }
        out_rows.append(row)
        print(f"min_nonaf={min_nonaf:3.0f}s | {split_type:20s} | n={len(df):3d} ({row['n_patients']} pts) | "
              f"Ord={ord_a:.4f} -> BayesPost={pos_a:.4f} (d={pos_a-ord_a:+.4f} [{ci_a_lo:+.4f},{ci_a_hi:+.4f}]) | "
              f"Brier={pos_b:.4f} (d={pos_b-ord_b:+.4f}) | +RelDens={rel_a:.4f}")
    return out_rows


def main():
    print("Running synthetic regression test...")
    synthetic_regression_test()
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    print("\nRunning sustained-outcome leakage ledger...")
    audit_leakage(ri)
    print("\nRunning corrected non-overlapping sustained-spell predictions...")
    all_rows = []
    for min_nonaf in [30.0, 60.0, 300.0]:
        sp_df = build_nonoverlapping_sustained_spells(ri, min_nonaf_term_sec=min_nonaf)
        all_rows.extend(evaluate_spells(sp_df, min_nonaf))
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "sustained_outcome_corrected_predictions.csv", index=False)
    print("Saved sustained_outcome_leakage_ledger.csv and sustained_outcome_corrected_predictions.csv.")


if __name__ == "__main__":
    main()
