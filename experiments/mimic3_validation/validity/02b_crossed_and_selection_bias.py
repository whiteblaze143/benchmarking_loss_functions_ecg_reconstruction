"""Part 2 & 3 (Final Research Lock): Crossed density-termination Cox models with 2,000 paired patient-bootstrap replicates,
exact observed coefficient differences vs bootstrap means, and full-population vs matched-subset selection-bias assessment."""
import os, sys, glob, concurrent.futures
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
HOLTER_DIR = f"{BASE}/work/holter_preds"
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

def harmonize_within_mask(ivs, mask_ivs, bridge_s=60.0, min_dur_s=60.0):
    out = []
    for u0, u1 in mask_ivs:
        sub = [(max(a, u0), min(b, u1)) for a, b in ivs if b > u0 and a < u1]
        if not sub: continue
        m = merge_ivs(sub, gap_tol=bridge_s)
        if min_dur_s > 0: m = [(a, b) for a, b in m if (b - a) >= min_dur_s]
        out.extend(m)
    return out

def compute_6h_history_features(af_ivs, mask_ivs, t_onset):
    win_lo, win_hi = t_onset - 21600.0, t_onset
    if win_lo < -1e-6: return None
    u_win = intersect_ivs(mask_ivs, [(win_lo, win_hi)])
    u_sec = sum(b - a for a, b in u_win)
    if u_sec < 0.90 * 21600.0: return None
    hist_af = [(a - win_lo, b - win_lo) for a, b in intersect_ivs(af_ivs, u_win)]
    af_sec = sum(b - a for a, b in hist_af)
    if af_sec <= 0 or af_sec >= 21600.0: return None
    D = charitos_density(hist_af, 21600.0)
    if D is None: return None
    return {
        "density_01": D * 10.0, "burden_01": (af_sec / 21600.0) * 10.0,
        "prior_ep": float(len(hist_af)), "longest_share": max(b - a for a, b in hist_af) / af_sec,
        "recency_h": (21600.0 - hist_af[-1][1]) / 3600.0,
        "hist_usable_frac": u_sec / 21600.0
    }

def fit_cox_clustered(df_fit):
    cols = ["dur_s", "event", "patient_id", "density_01", "burden_01", "prior_ep", "longest_share", "recency_h"]
    d = df_fit[cols].dropna().copy()
    if len(d) < 15 or d["event"].sum() < 10 or d["patient_id"].nunique() < 5: return None
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(d, duration_col="dur_s", event_col="event", cluster_col="patient_id")
    s = cph.summary.loc["density_01"]
    return {
        "n_episodes": len(d), "n_events": int(d["event"].sum()), "n_patients": int(d["patient_id"].nunique()),
        "log_hr_per_01": float(s["coef"]), "se": float(s["se(coef)"]),
        "hr_per_01": float(s["exp(coef)"]), "hr_lo": float(s["exp(coef) lower 95%"]), "hr_hi": float(s["exp(coef) upper 95%"]),
        "p": float(s["p"])
    }

def _boot_chunk(args):
    ga, gb, pts, seeds = args
    cols = ["dur_s", "event", "patient_id", "density_01", "burden_01", "prior_ep", "longest_share", "recency_h"]
    diffs = []
    for sd in seeds:
        rng = np.random.RandomState(sd)
        samp = rng.choice(pts, size=len(pts), replace=True)
        da = pd.concat([ga[p][cols].assign(patient_id=f"b{i}") for i, p in enumerate(samp)], ignore_index=True)
        db = pd.concat([gb[p][cols].assign(patient_id=f"b{i}") for i, p in enumerate(samp)], ignore_index=True)
        try:
            ca = CoxPHFitter(penalizer=0.05).fit(da, duration_col="dur_s", event_col="event", cluster_col="patient_id")
            cb = CoxPHFitter(penalizer=0.05).fit(db, duration_col="dur_s", event_col="event", cluster_col="patient_id")
            diffs.append(float(cb.params_["density_01"] - ca.params_["density_01"]))
        except Exception:
            continue
    return diffs

def paired_boot_diff_2000(df_a, df_b, n_boot=2000):
    pts = sorted(set(df_a["patient_id"]).intersection(set(df_b["patient_id"])))
    if len(pts) < 6: return 0, np.nan, np.nan, np.nan
    ga = {p: g for p, g in df_a.groupby("patient_id")}
    gb = {p: g for p, g in df_b.groupby("patient_id")}
    seeds = np.arange(10000, 10000 + n_boot + 200)
    chunks = np.array_split(seeds[:n_boot], 8)
    diffs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_boot_chunk, [(ga, gb, pts, c) for c in chunks]):
            diffs.extend(res)
    return len(diffs), float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

def main():
    rhy = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_rhythm_intervals.parquet")
    runs = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_af_runs.parquet")
    pqs = sorted(glob.glob(f"{HOLTER_DIR}/*.parquet"))

    model_rows = []
    support_rows = []
    sel_rows = []

    for det in ["ArNet2", "ArNetECG"]:
        for min_ep_label, min_ep_s in [("ge60s", 60.0), ("ge360s", 360.0)]:
            data_arms = {"A_Ref_to_Ref": [], "B_Det_to_Ref": [], "C_Ref_to_Det": [], "D_Det_to_Det": []}
            full_ref_eligible = []
            counts = {"ref_total": 0, "det_total": 0, "matched_pairs": 0, "unmatched_ref": 0, "unmatched_det": 0}

            for p in pqs:
                fn = os.path.basename(p)[:-8]
                ds, rid = fn.split("_", 1)
                pq = pd.read_parquet(p)
                gd = pq[pq["detector"] == det]
                if gd.empty: continue
                max_t = float(gd["end_sec"].max())
                sub_k = rhy[(rhy["dataset"] == ds) & (rhy["record_id"].astype(str) == rid) & rhy["rhythm_known"].astype(bool)]
                pid = f"{ds}_{sub_k['patient_id'].iloc[0]}" if len(sub_k) else f"{ds}_{rid}"
                k_ivs = merge_ivs([(max(0.0, float(a)), min(max_t, float(b))) for a, b in zip(sub_k["start_time_s"], sub_k["end_time_s"]) if float(a) < max_t])
                u = gd[gd["usable"]].sort_values("start_sec")
                u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
                cm = intersect_ivs(k_ivs, u_ivs)

                sub_af = runs[(runs["dataset"] == ds) & (runs["record_id"].astype(str) == rid)]
                ref_raw = merge_ivs([(max(0.0, float(a)), min(max_t, float(b))) for a, b in zip(sub_af["start_time_s"], sub_af["end_time_s"]) if float(a) < max_t])
                pos = u[u["pred"] == 1]
                det_raw = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)], gap_tol=0.0)

                ref_h = harmonize_within_mask(ref_raw, cm, bridge_s=60.0, min_dur_s=60.0)
                det_h = harmonize_within_mask(det_raw, cm, bridge_s=60.0, min_dur_s=60.0)

                ref_idx = [(a, b, any(u0 - 1e-6 <= a and b <= u1 + 1e-6 and b < u1 - 2.0 for u0, u1 in cm)) for a, b in ref_h if a >= 21600.0 and (b - a) >= min_ep_s]
                det_idx = [(a, b, any(u0 - 1e-6 <= a and b <= u1 + 1e-6 and b < u1 - 2.0 for u0, u1 in cm)) for a, b in det_h if a >= 21600.0 and (b - a) >= min_ep_s]
                counts["ref_total"] += len(ref_idx)
                counts["det_total"] += len(det_idx)

                used_d = set()
                matched_here = 0
                for ra, rb, rev in ref_idx:
                    f_ref = compute_6h_history_features(ref_h, cm, ra)
                    best_j, best_ov = None, 0.0
                    for j, (da, db, dev_f) in enumerate(det_idx):
                        if j in used_d: continue
                        ov = max(0.0, min(rb, db) - max(ra, da))
                        if ov > best_ov: best_ov, best_j = ov, j
                    is_matched = False
                    if best_j is not None and f_ref is not None:
                        da, db, dev_f = det_idx[best_j]
                        f_det = compute_6h_history_features(det_h, cm, da)
                        if f_det is not None:
                            used_d.add(best_j)
                            matched_here += 1
                            is_matched = True
                            data_arms["A_Ref_to_Ref"].append({"patient_id": pid, "dur_s": rb - ra, "event": int(rev), **f_ref})
                            data_arms["B_Det_to_Ref"].append({"patient_id": pid, "dur_s": rb - ra, "event": int(rev), **f_det})
                            data_arms["C_Ref_to_Det"].append({"patient_id": pid, "dur_s": db - da, "event": int(dev_f), **f_ref})
                            data_arms["D_Det_to_Det"].append({"patient_id": pid, "dur_s": db - da, "event": int(dev_f), **f_det})
                    if f_ref is not None:
                        full_ref_eligible.append({"dataset": ds, "patient_id": pid, "dur_s": rb - ra, "event": int(rev), "matched": is_matched, **f_ref})

                counts["matched_pairs"] += matched_here
                counts["unmatched_ref"] += len(ref_idx) - matched_here
                counts["unmatched_det"] += len(det_idx) - matched_here

            support_rows.append({"detector": det, "min_ep": min_ep_label, **counts})
            dfs_arm = {k: pd.DataFrame(v) for k, v in data_arms.items()}
            df_full_ref = pd.DataFrame(full_ref_eligible)

            # Fit Reference-only Cox on FULL eligible population vs Matched-subset (A)
            res_full = fit_cox_clustered(df_full_ref)
            res_A = fit_cox_clustered(dfs_arm["A_Ref_to_Ref"])
            if res_full:
                model_rows.append({
                    "detector": det, "min_ep": min_ep_label, "arm": "FULL_ELIGIBLE_Ref_to_Ref", **res_full,
                    "obs_delta_log_hr_vs_A": res_full["log_hr_per_01"] - (res_A["log_hr_per_01"] if res_A else 0.0),
                    "n_boot": 0, "boot_mean_delta": np.nan, "delta_ci_lo": np.nan, "delta_ci_hi": np.nan
                })

            for arm_name in ["A_Ref_to_Ref", "B_Det_to_Ref", "C_Ref_to_Det", "D_Det_to_Det"]:
                res = fit_cox_clustered(dfs_arm[arm_name])
                if res is None: continue
                obs_delta = res["log_hr_per_01"] - res_A["log_hr_per_01"]
                if arm_name != "A_Ref_to_Ref":
                    nb, b_mean, d_lo, d_hi = paired_boot_diff_2000(dfs_arm["A_Ref_to_Ref"], dfs_arm[arm_name], n_boot=2000)
                else:
                    nb, b_mean, d_lo, d_hi = 0, 0.0, 0.0, 0.0
                model_rows.append({
                    "detector": det, "min_ep": min_ep_label, "arm": arm_name, **res,
                    "obs_delta_log_hr_vs_A": obs_delta, "n_boot": nb, "boot_mean_delta": b_mean,
                    "delta_ci_lo": d_lo, "delta_ci_hi": d_hi
                })

            # Selection-bias comparison: matched vs unmatched reference episodes
            for m_flag, grp in df_full_ref.groupby("matched"):
                sel_rows.append({
                    "detector": det, "min_ep": min_ep_label, "matched_to_detector": bool(m_flag),
                    "n_ep": len(grp), "n_pts": grp["patient_id"].nunique(),
                    "median_dur_min": float(grp["dur_s"].median() / 60.0),
                    "mean_burden_01": float(grp["burden_01"].mean()),
                    "mean_density_01": float(grp["density_01"].mean()),
                    "mean_hist_usable_frac": float(grp["hist_usable_frac"].mean()),
                    "iridia_frac": float((grp["dataset"] == "IRIDIA-AF").mean()),
                    "shdb_frac": float((grp["dataset"] == "SHDB-AF").mean()),
                    "ltafdb_frac": float((grp["dataset"] == "LTAFDB").mean()),
                })

    pd.DataFrame(model_rows).to_csv(f"{OUT}/crossed_density_termination_models.csv", index=False)
    pd.DataFrame(support_rows).to_csv(f"{OUT}/crossed_density_termination_support.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{OUT}/selection_bias_matched_vs_unmatched.csv", index=False)
    print("=== UPDATED CROSSED DENSITY-TERMINATION MODELS (2000-BOOT, EXACT OBS DELTA) ===")
    print(pd.DataFrame(model_rows)[["detector", "min_ep", "arm", "n_episodes", "hr_per_01", "hr_lo", "hr_hi", "obs_delta_log_hr_vs_A", "n_boot", "boot_mean_delta", "delta_ci_lo", "delta_ci_hi"]].to_string(index=False))
    print("\n=== SELECTION BIAS: MATCHED vs UNMATCHED REFERENCE EPISODES ===")
    print(pd.DataFrame(sel_rows).to_string(index=False))

if __name__ == "__main__":
    main()
