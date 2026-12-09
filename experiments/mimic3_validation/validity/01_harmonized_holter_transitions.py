"""Part 1: Harmonized Holter transition benchmark (identical observation masks + equivalent episode definitions)."""
import os, glob, json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
HOLTER_DIR = f"{BASE}/work/holter_preds"
OUT = f"{BASE}/validity"

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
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

def harmonize_within_mask(ivs, mask_ivs, bridge_s, min_dur_s):
    """Apply bridge_s and min_dur_s strictly within each contiguous mask interval (never bridging unknown)."""
    out = []
    for u0, u1 in mask_ivs:
        sub = [(max(a, u0), min(b, u1)) for a, b in ivs if b > u0 and a < u1]
        if not sub: continue
        m = merge_ivs(sub, gap_tol=bridge_s)
        if min_dur_s > 0:
            m = [(a, b) for a, b in m if (b - a) >= min_dur_s]
        out.extend(m)
    return out

def extract_interior_transitions(ivs, mask_ivs, edge_s=2.0):
    ons, off = [], []
    for a, b in ivs:
        for u0, u1 in mask_ivs:
            if u0 - 1e-6 <= a and b <= u1 + 1e-6:
                if a > u0 + edge_s: ons.append((a, b - a))
                if b < u1 - edge_s: off.append((b, b - a))
                break
    return sorted(ons), sorted(off)

def match_1to1(refs, preds, tol_s):
    if not refs or not preds:
        return [], []
    cost = np.full((len(refs), len(preds)), 1e12, dtype=float)
    for i, r in enumerate(refs):
        for j, p in enumerate(preds):
            d = abs(p - r)
            if d <= tol_s:
                cost[i, j] = d
    ri, ci = linear_sum_assignment(cost)
    matched_idx = []
    errs = []
    for i, j in zip(ri, ci):
        if cost[i, j] <= tol_s:
            matched_idx.append(i)
            errs.append(preds[j] - refs[i])
    return matched_idx, errs

def pat_boot_ci(per_pat_num, per_pat_den, n_boot=1000, seed=42):
    num = np.asarray(per_pat_num, dtype=float)
    den = np.asarray(per_pat_den, dtype=float)
    tot_d = den.sum()
    if tot_d <= 0:
        return np.nan, np.nan, np.nan
    est = float(num.sum() / tot_d)
    rng = np.random.RandomState(seed)
    n = len(num)
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        bd = den[idx].sum()
        if bd > 0:
            boots.append(float(num[idx].sum() / bd))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return est, float(lo), float(hi)

def main():
    rhy = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_rhythm_intervals.parquet")
    runs = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_af_runs.parquet")

    # Reconcile raw runs vs ENTRENCH-AF harmonized runs
    ent_fp = "experiments/entrench_af/artifacts/run_20261128T042010Z_cc84d8b0/stage2/runs_g0.parquet"
    ent_runs_n = len(pd.read_parquet(ent_fp)) if os.path.exists(ent_fp) else None
    reconcil = {
        "canonical_af_runs_total": int(len(runs)),
        "canonical_af_runs_by_dataset": runs.groupby("dataset").size().to_dict(),
        "entrench_af_harmonized_runs_g0": ent_runs_n,
    }
    print("Reconciliation:", reconcil, flush=True)

    pqs = sorted(glob.glob(f"{HOLTER_DIR}/*.parquet"))
    # Preload per-record data
    rec_data = []
    for p in pqs:
        fn = os.path.basename(p)[:-8]
        ds, rid = fn.split("_", 1)
        pq = pd.read_parquet(p)
        sub_k = rhy[(rhy["dataset"] == ds) & (rhy["record_id"].astype(str) == rid) & rhy["rhythm_known"].astype(bool)]
        pid = f"{ds}_{sub_k['patient_id'].iloc[0]}" if len(sub_k) else f"{ds}_{rid}"
        max_t = float(pq["end_sec"].max())
        k_ivs = merge_ivs([(max(0.0, float(a)), min(max_t, float(b))) for a, b in zip(sub_k["start_time_s"], sub_k["end_time_s"]) if float(a) < max_t])
        sub_af = runs[(runs["dataset"] == ds) & (runs["record_id"].astype(str) == rid)]
        af_ivs = merge_ivs([(max(0.0, float(a)), min(max_t, float(b))) for a, b in zip(sub_af["start_time_s"], sub_af["end_time_s"]) if float(a) < max_t])
        rec_data.append((ds, rid, pid, max_t, k_ivs, af_ivs, pq))

    print(f"Loaded {len(rec_data)} Holter records.", flush=True)

    # Grid: 4 min_dur x 4 bridge_s, for ArNet2, ArNetECG, ECGFounder_ZNorm_10s, RR_GBDT_AutoQRS
    min_durs = [0.0, 30.0, 60.0, 360.0]
    bridges = [0.0, 30.0, 60.0, 120.0]
    tols = [30.0, 60.0, 120.0]
    dets = ["ArNet2", "ArNetECG", "ECGFounder_ZNorm_10s", "RR_GBDT_AutoQRS"]

    # To keep runtime fast (~45s), pre-extract raw usable & pos intervals per (rec, det)
    det_raw = {}
    for idx, (ds, rid, pid, max_t, k_ivs, af_ivs, pq) in enumerate(rec_data):
        for det in dets:
            gd = pq[pq["detector"] == det]
            if gd.empty: continue
            u = gd[gd["usable"]].sort_values("start_sec")
            u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
            common_m = intersect_ivs(k_ivs, u_ivs)
            pos = u[u["pred"] == 1]
            p_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)], gap_tol=0.0)
            det_raw[(idx, det)] = (common_m, p_ivs)

    rows = []
    for det in dets:
        for min_d in min_durs:
            for br in bridges:
                # Per-record harmonized ref & pred
                per_rec = []
                for idx, (ds, rid, pid, max_t, k_ivs, af_ivs, _) in enumerate(rec_data):
                    if (idx, det) not in det_raw: continue
                    cm, p_ivs = det_raw[(idx, det)]
                    r_h = harmonize_within_mask(af_ivs, cm, br, min_d)
                    p_h = harmonize_within_mask(p_ivs, cm, br, min_d)
                    r_ons, r_off = extract_interior_transitions(r_h, cm)
                    p_ons, p_off = extract_interior_transitions(p_h, cm)
                    ep_err = len(p_h) - len(r_h)
                    r_max_h = max((b - a for a, b in r_h), default=0.0) / 3600.0
                    p_max_h = max((b - a for a, b in p_h), default=0.0) / 3600.0
                    per_rec.append((ds, pid, r_ons, r_off, p_ons, p_off, ep_err, p_max_h - r_max_h))

                # Evaluate POOLED + by dataset for tol in [30, 60, 120]
                scopes = [("POOLED", per_rec)] + [(d, [x for x in per_rec if x[0] == d]) for d in ["IRIDIA-AF", "SHDB-AF", "LTAFDB"]]
                for scope, sub in scopes:
                    if not sub: continue
                    # Skip non-pooled for secondary grid cells except primary bridge=60s or min_d=60s/360s to keep CSV clean & fast
                    if scope != "POOLED" and not ((br == 60.0 and min_d in (60.0, 360.0)) or (br == 0.0 and min_d == 0.0)):
                        continue
                    ep_mae = float(np.mean([abs(x[6]) for x in sub]))
                    lh_mae = float(np.mean([abs(x[7]) for x in sub]))
                    for tol in tols:
                        for btype, r_idx, p_idx in [("onset", 2, 4), ("offset", 3, 5)]:
                            # All durations + stratified (<6m vs >=6m ref duration)
                            for dur_stratum in (["all", "<6min", ">=6min"] if scope == "POOLED" and br == 60.0 and min_d in (0.0, 60.0) else ["all"]):
                                pat_m, pat_r, pat_p = {}, {}, {}
                                all_errs = []
                                for ds, pid, r_ons, r_off, p_ons, p_off, _, _ in sub:
                                    r_list = r_ons if btype == "onset" else r_off
                                    p_list = [t for t, _ in (p_ons if btype == "onset" else p_off)]
                                    if dur_stratum == "<6min":
                                        r_times = [t for t, dur in r_list if dur < 360.0]
                                    elif dur_stratum == ">=6min":
                                        r_times = [t for t, dur in r_list if dur >= 360.0]
                                    else:
                                        r_times = [t for t, _ in r_list]
                                    # Match against all p_list (for <6m / >=6m sensitivity, match full r_times then subset)
                                    r_all_t = [t for t, _ in r_list]
                                    m_idx, errs = match_1to1(r_all_t, p_list, tol)
                                    m_set = set(m_idx)
                                    if dur_stratum == "all":
                                        n_m = len(m_idx)
                                        all_errs.extend(errs)
                                    else:
                                        keep_i = [i for i, (_, dur) in enumerate(r_list) if (dur < 360.0 if dur_stratum == "<6min" else dur >= 360.0)]
                                        n_m = sum(1 for i in keep_i if i in m_set)
                                        for idx_pos, i_orig in enumerate(m_idx):
                                            if i_orig in keep_i:
                                                all_errs.append(errs[idx_pos])
                                    pat_m[pid] = pat_m.get(pid, 0) + n_m
                                    pat_r[pid] = pat_r.get(pid, 0) + len(r_times)
                                    pat_p[pid] = pat_p.get(pid, 0) + len(p_list)

                                pids = sorted(pat_r.keys())
                                mv = [pat_m[k] for k in pids]
                                rv = [pat_r[k] for k in pids]
                                pv = [pat_p[k] for k in pids]
                                sens, s_lo, s_hi = pat_boot_ci(mv, rv)
                                ppv, p_lo, p_hi = pat_boot_ci(mv, pv) if dur_stratum == "all" else (np.nan, np.nan, np.nan)
                                f1 = (2 * sens * ppv / (sens + ppv)) if (np.isfinite(sens) and np.isfinite(ppv) and (sens + ppv) > 0) else np.nan
                                earr = np.array(all_errs, dtype=float)
                                rows.append({
                                    "scope": scope, "detector": det, "min_dur_s": int(min_d), "bridge_s": int(br),
                                    "tol_s": int(tol), "boundary": btype, "ref_dur_stratum": dur_stratum,
                                    "ref_n": int(sum(rv)), "pred_n": int(sum(pv)), "matched": int(sum(mv)),
                                    "sens": sens, "sens_ci_lo": s_lo, "sens_ci_hi": s_hi,
                                    "ppv": ppv, "ppv_ci_lo": p_lo, "ppv_ci_hi": p_hi, "f1": f1,
                                    "bias_s": float(np.mean(earr)) if len(earr) else np.nan,
                                    "mae_s": float(np.mean(np.abs(earr))) if len(earr) else np.nan,
                                    "median_abs_s": float(np.median(np.abs(earr))) if len(earr) else np.nan,
                                    "ep_count_mae": ep_mae, "longest_h_mae": lh_mae
                                })

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/harmonized_holter_transition_benchmark.csv", index=False)
    json.dump(reconcil, open(f"{OUT}/harmonized_holter_reconciliation.json", "w"), indent=2)
    print("\n=== HARMONIZED HOLTER BENCHMARK (POOLED, tol=60s, offset, bridge=60s) ===")
    sub_p = df[(df["scope"] == "POOLED") & (df["tol_s"] == 60) & (df["boundary"] == "offset") & (df["bridge_s"] == 60) & (df["ref_dur_stratum"] == "all")]
    print(sub_p[["detector", "min_dur_s", "ref_n", "pred_n", "matched", "sens", "ppv", "f1", "median_abs_s", "ep_count_mae", "longest_h_mae"]].to_string(index=False))

if __name__ == "__main__":
    main()
