"""Part 3: Rebuild Pilot-50 landmark survival models (30s, 60s, 6m, 30m) with delayed entry,
known-onset right-censored episodes, 6h & 12h complete vs incomplete pre-onset histories,
patient-weighted & episode-weighted Cox, LOPO influence, top-3 exclusion, and crossed ArNet2/ArNetECG."""
import os, sys, glob
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
PRED_DIR = f"{BASE}/predictions_pilot50"
OUT = f"{BASE}/validity"

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [(float(a), float(b)) for a, b in out]

def intersect_ivs(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo: out.append((lo, hi))
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return out

def decode_within_usable(df_det, strategy):
    gap_tol = 60.0 if "bridge60s" in strategy else 0.0
    min_dur = 60.0 if "min60s" in strategy else 0.0
    u = df_det[df_det["usable"]].sort_values(["block_idx", "start_sec"])
    u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)]
    dec = []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp: continue
        m = merge_ivs(sp, gap_tol=gap_tol)
        if min_dur > 0: m = [(a, b) for a, b in m if (b - a) >= min_dur]
        dec.extend(m)
    return dec, u_ivs

def causal_history(af_ivs, u_ivs, t_ons, win_s, min_cov=1.0):
    lo, hi = t_ons - win_s, t_ons
    if lo < -1e-6:
        return None
    u_w = intersect_ivs(u_ivs, [(lo, hi)])
    u_s = sum(b - a for a, b in u_w)
    if u_s < min_cov * win_s - 5.0:
        return None
    af_w = [(a - lo, b - lo) for a, b in intersect_ivs(af_ivs, u_w)]
    af_s = sum(b - a for a, b in af_w)
    if af_s <= 0 or af_s >= win_s:
        return None
    D = charitos_density(af_w, win_s)
    if D is None:
        return None
    return {"density_01": D * 10.0, "burden_01": (af_s / win_s) * 10.0, "prior_ep": float(len(af_w)), "longest_share": max(b - a for a, b in af_w) / af_s}

def fit_cox_wt(df, entry_s, weights_col=None):
    d = df[df["dur_s"] > entry_s].copy()
    if len(d) < 12 or d["event"].sum() < 8 or d["patient_id"].nunique() < 4:
        return None
    d["entry_s"] = entry_s
    cols = ["dur_s", "entry_s", "event", "patient_id", "density_01", "burden_01", "prior_ep", "longest_share"]
    if weights_col: cols.append(weights_col)
    d = d[cols].dropna()
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(d, duration_col="dur_s", entry_col="entry_s", event_col="event", cluster_col="patient_id", weights_col=weights_col, robust=True)
    s = cph.summary.loc["density_01"]
    return {
        "n_ep": len(d), "n_offsets": int(d["event"].sum()), "n_censored": int((1 - d["event"]).sum()),
        "n_pts": int(d["patient_id"].nunique()),
        "hr_01": float(s["exp(coef)"]), "hr_lo": float(s["exp(coef) lower 95%"]), "hr_hi": float(s["exp(coef) upper 95%"]),
        "log_hr": float(s["coef"]), "p": float(s["p"])
    }

def main():
    auth = pd.read_csv(f"{OUT}/pilot50_authoritative_manifest.csv")
    locked_wfs = set(auth["wf_filename"].astype(str))
    locked_sids = set(auth["subject_id"].astype(int))
    pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
    assert len(pqs) == 50, f"Expected 50 locked files, got {len(pqs)}"
    preds = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)
    assert set(preds["wf_filename"].unique()) == locked_wfs
    assert set(preds["subject_id"].astype(int).unique()).issubset(locked_sids)

    configs = [
        ("ArNet2", "bridge60s_min60s", "ArNet2_decoded"),
        ("ArNet2", "raw", "ArNet2_raw"),
        ("ArNetECG", "bridge60s_min60s", "ArNetECG_decoded"),
        ("ArNetECG", "raw", "ArNetECG_raw"),
    ]

    # Pre-decode per wf
    dec_map = {}
    for wf, g_wf in preds.groupby("wf_filename"):
        sid = int(g_wf["subject_id"].iloc[0])
        for det, st, lab in configs:
            af, u = decode_within_usable(g_wf[g_wf["detector"] == det], st)
            dec_map[(wf, lab)] = (sid, af, u)

    model_rows = []
    lopo_rows = []

    for lab in [c[2] for c in configs]:
        for win_name, win_s in [("6h", 21600.0), ("12h", 43200.0)]:
            for cov_name, min_cov in [("complete_100pct", 0.995), ("incomplete_ge90pct", 0.90)]:
                ep_list = []
                for (wf, l2), (sid, af, u) in dec_map.items():
                    if l2 != lab: continue
                    for a, b in af:
                        # Known-onset episode: onset must be strictly interior to usable block (not at block start)
                        blk = next(((u0, u1) for u0, u1 in u if u0 - 1e-6 <= a and a <= u1 + 1e-6), None)
                        if blk is None or a <= blk[0] + 1.0:
                            continue  # left-censored onset excluded
                        # Observed offset if b < blk[1] - 1.0, else right-censored at blk[1]
                        ev = int(b < blk[1] - 1.0)
                        dur = (b - a) if ev else (min(b, blk[1]) - a)
                        if dur < 30.0:
                            continue
                        feat = causal_history(af, u, a, win_s, min_cov=min_cov)
                        if feat is None:
                            continue
                        ep_list.append({"patient_id": str(sid), "wf": wf, "dur_s": dur, "event": ev, **feat})

                df_ep = pd.DataFrame(ep_list)
                if df_ep.empty: continue
                # Patient weights = 1 / n_ep_per_patient
                cnts = df_ep["patient_id"].value_counts()
                df_ep["pat_wt"] = df_ep["patient_id"].map(lambda p: 1.0 / cnts[p])

                for lm_name, lm_s in [("30s", 30.0), ("60s", 60.0), ("6min", 360.0), ("30min", 1800.0)]:
                    if cov_name == "incomplete_ge90pct" and lm_name not in ("60s", "6min"):
                        continue
                    for wt_mode, wcol in [("episode_weighted", None), ("patient_weighted", "pat_wt")]:
                        res = fit_cox_wt(df_ep, lm_s, wcol)
                        if res:
                            model_rows.append({"estimator": lab, "pre_win": win_name, "coverage": cov_name, "landmark": lm_name, "weighting": wt_mode, **res})

                # LOPO & Top-3 exclusion on 6h complete_100pct at 60s and 6min landmarks
                if win_name == "6h" and cov_name == "complete_100pct" and lab in ("ArNet2_decoded", "ArNetECG_decoded"):
                    top3 = cnts.head(3).index.tolist()
                    for lm_name, lm_s in [("60s", 60.0), ("6min", 360.0)]:
                        r_excl3 = fit_cox_wt(df_ep[~df_ep["patient_id"].isin(top3)], lm_s, None)
                        if r_excl3:
                            lopo_rows.append({"estimator": lab, "landmark": lm_name, "excluded_patient": "TOP3_CONTRIBUTORS", **r_excl3})
                        for pt in sorted(df_ep["patient_id"].unique()):
                            r_lo = fit_cox_wt(df_ep[df_ep["patient_id"] != pt], lm_s, None)
                            if r_lo:
                                lopo_rows.append({"estimator": lab, "landmark": lm_name, "excluded_patient": pt, **r_lo})

    # Crossed Pilot-50: ArNet2_decoded density -> ArNetECG_decoded termination & vice versa (6h, >=90% cov, 60s & 6m)
    wfs = sorted({wf for wf, _ in dec_map})
    for exp_lab, out_lab in [("ArNet2_decoded", "ArNetECG_decoded"), ("ArNetECG_decoded", "ArNet2_decoded")]:
        ep_c = []
        for wf in wfs:
            sid, af_exp, u_exp = dec_map[(wf, exp_lab)]
            _, af_out, u_out = dec_map[(wf, out_lab)]
            for a, b in af_out:
                blk = next(((u0, u1) for u0, u1 in u_out if u0 - 1e-6 <= a and a <= u1 + 1e-6), None)
                if blk is None or a <= blk[0] + 1.0: continue
                ev = int(b < blk[1] - 1.0)
                dur = (b - a) if ev else (min(b, blk[1]) - a)
                if dur < 60.0: continue
                feat = causal_history(af_exp, u_exp, a, 21600.0, min_cov=0.90)
                if feat is None: continue
                ep_c.append({"patient_id": str(sid), "dur_s": dur, "event": ev, **feat})
        dc = pd.DataFrame(ep_c)
        if not dc.empty:
            for lm_name, lm_s in [("60s", 60.0), ("6min", 360.0)]:
                rc = fit_cox_wt(dc, lm_s, None)
                if rc:
                    model_rows.append({"estimator": f"Crossed_{exp_lab}_to_{out_lab}", "pre_win": "6h", "coverage": "incomplete_ge90pct", "landmark": lm_name, "weighting": "episode_weighted", **rc})

    mdf = pd.DataFrame(model_rows)
    ldf = pd.DataFrame(lopo_rows)
    mdf.to_csv(f"{OUT}/pilot50_landmark_survival_models.csv", index=False)
    ldf.to_csv(f"{OUT}/pilot50_patient_influence.csv", index=False)
    print("=== PILOT-50 SURVIVAL MODELS (6h complete_100pct, 60s & 6min landmarks) ===")
    print(mdf[(mdf["pre_win"] == "6h") & (mdf["coverage"] == "complete_100pct") & (mdf["landmark"].isin(["60s", "6min"]))].to_string(index=False))
    print("\n=== PILOT-50 CROSSED & TOP-3 INFLUENCE ===")
    print(mdf[mdf["estimator"].str.startswith("Crossed_")].to_string(index=False))
    print(ldf[ldf["excluded_patient"] == "TOP3_CONTRIBUTORS"].to_string(index=False))

if __name__ == "__main__":
    main()
