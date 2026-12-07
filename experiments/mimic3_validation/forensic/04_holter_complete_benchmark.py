"""Priority 5: Transition-local boundary benchmark + stratified density & termination recovery on 246 independent Holter records."""
import os, glob
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, weibull_min

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
HOLTER_DIR = f"{BASE}/work/holter_preds"
FOR = f"{BASE}/forensic"
TAB = f"{BASE}/tables"

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [(float(a), float(b)) for a, b in out]

def match_1to1(refs, preds, tol_s):
    if not refs or not preds:
        return [], len(refs), len(preds)
    cost = np.full((len(refs), len(preds)), 1e12, dtype=float)
    for i, r in enumerate(refs):
        for j, p in enumerate(preds):
            d = abs(p - r)
            if d <= tol_s: cost[i, j] = d
    ri, ci = linear_sum_assignment(cost)
    errs = [preds[j] - refs[i] for i, j in zip(ri, ci) if cost[i, j] <= tol_s]
    return errs, len(refs) - len(errs), len(preds) - len(errs)

def extract_transitions(gd, strategy, max_t=86400.0):
    gap_tol = 60.0 if "bridge60s" in strategy else (30.0 if "bridge30s" in strategy else 0.0)
    min_dur = 60.0 if "min60s" in strategy else 0.0
    u = gd[gd["usable"] & (gd["end_sec"] <= max_t)].sort_values("start_sec")
    u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)]
    onsets, offsets = [], []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp: continue
        m = merge_ivs(sp, gap_tol=gap_tol)
        if min_dur > 0: m = [(a, b) for a, b in m if (b - a) >= min_dur]
        for a, b in m:
            if a > u0 + 1.0: onsets.append(a)
            if b < u1 - 1.0: offsets.append(b)
    return sorted(onsets), sorted(offsets)

def main():
    # 1. Print existing Stage 2 summary first
    s2 = pd.read_csv(f"{TAB}/stage2_holter_density_summary.csv")
    print("=== STAGE 2 HOLTER DENSITY SUMMARY (6h, 12h, 24h) ===")
    print(s2[s2["strategy"].isin(["raw", "bridge30s", "min60s", "bridge60s_min60s", "bridge120s_min60s", "bridge300s_min60s"]) & (s2["horizon"] == "24h")].to_string(index=False))

    # 2. Stratified by burden & episode count on 24h (ArNet2_decoded vs ArNetECG_decoded vs ECGFounder_decoded)
    r24 = pd.read_csv(f"{TAB}/stage2_holter_density_records.csv")
    r24 = r24[(r24["horizon"] == "24h") & (r24["strategy"] == "bridge60s_min60s")].copy()
    r24["bur_bin"] = pd.cut(r24["ref_burden"], bins=[-0.01, 0.001, 0.20, 0.80, 0.999, 1.01], labels=["ZERO", "LOW_<20%", "MID_20_80%", "HIGH_80_99%", "ALL_AF"])
    strat_rows = []
    for (det, bb), g in r24.groupby(["detector", "bur_bin"], observed=True):
        both = g.dropna(subset=["ref_density", "pred_density"])
        strat_rows.append({
            "detector": det, "burden_bin": bb, "n_records": len(g),
            "burden_mae": float(g["burden_err"].abs().mean()),
            "n_both_D": len(both),
            "density_mae": float(both["density_err"].abs().mean()) if len(both) else np.nan,
            "density_bias": float(both["density_err"].mean()) if len(both) else np.nan,
            "ep_err_mae": float(g["ep_err"].abs().mean()),
        })
    pd.DataFrame(strat_rows).to_csv(f"{FOR}/holter_24h_stratified_burden.csv", index=False)

    # 3. Transition-local matching on 246 independent Holter records
    runs = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_af_runs.parquet")
    pqs = sorted(glob.glob(f"{HOLTER_DIR}/*.parquet"))
    t_rows = []
    for det in ["ArNet2", "ArNetECG", "ECGFounder_ZNorm_10s", "RR_GBDT_AutoQRS"]:
        for strat in ["raw", "bridge60s_min60s"]:
            for tol in [10.0, 30.0, 60.0, 120.0, 300.0]:
                ons_errs, off_errs = [], []
                n_ref_ons = n_ref_off = n_pred_ons = n_pred_off = 0
                for p in pqs:
                    fn = os.path.basename(p)[:-8]
                    ds, rid = fn.split("_", 1)
                    pq = pd.read_parquet(p)
                    gd = pq[pq["detector"] == det]
                    if gd.empty: continue
                    max_t = float(gd["end_sec"].max())
                    p_ons, p_off = extract_transitions(gd, strat, max_t)
                    sub_af = runs[(runs["dataset"] == ds) & (runs["record_id"].astype(str) == rid)]
                    ref_ivs = merge_ivs([(max(0.0, float(a)), min(max_t, float(b))) for a, b in zip(sub_af["start_time_s"], sub_af["end_time_s"]) if float(a) < max_t])
                    r_ons = sorted([a for a, b in ref_ivs if a > 5.0])
                    r_off = sorted([b for a, b in ref_ivs if b < max_t - 5.0])
                    n_ref_ons += len(r_ons); n_ref_off += len(r_off)
                    n_pred_ons += len(p_ons); n_pred_off += len(p_off)
                    eo, _, _ = match_1to1(r_ons, p_ons, tol)
                    ef, _, _ = match_1to1(r_off, p_off, tol)
                    ons_errs.extend(eo); off_errs.extend(ef)
                for btype, errs, n_r, n_p in [("onset", ons_errs, n_ref_ons, n_pred_ons), ("offset", off_errs, n_ref_off, n_pred_off)]:
                    arr = np.array(errs, dtype=float)
                    t_rows.append({
                        "detector": det, "strategy": strat, "tol_s": int(tol), "boundary": btype,
                        "ref_n": n_r, "pred_n": n_p, "matched": len(arr),
                        "sens": len(arr) / n_r if n_r else np.nan,
                        "ppv": len(arr) / n_p if n_p else np.nan,
                        "bias_s": float(np.mean(arr)) if len(arr) else np.nan,
                        "mae_s": float(np.mean(np.abs(arr))) if len(arr) else np.nan,
                        "median_abs_s": float(np.median(np.abs(arr))) if len(arr) else np.nan,
                    })
    tdf = pd.DataFrame(t_rows)
    tdf.to_csv(f"{FOR}/holter_transition_local_benchmark.csv", index=False)
    print("\n=== HOLTER TRANSITION-LOCAL BENCHMARK (tol=60s & 300s, bridge60s_min60s) ===")
    print(tdf[(tdf["strategy"] == "bridge60s_min60s") & (tdf["tol_s"].isin([60, 300]))].to_string(index=False))

    # 4. Reference vs Predicted Weibull shape k (24h completed episodes >= 60s)
    ref_durs = []
    for p in pqs:
        fn = os.path.basename(p)[:-8]
        ds, rid = fn.split("_", 1)
        sub_af = runs[(runs["dataset"] == ds) & (runs["record_id"].astype(str) == rid)]
        for a, b in zip(sub_af["start_time_s"], sub_af["end_time_s"]):
            if float(a) > 5.0 and float(b) < 86395.0 and (float(b) - float(a)) >= 60.0:
                ref_durs.append(float(b) - float(a))
    k_ref = weibull_min.fit(np.array(ref_durs), floc=0)[0]
    w2 = pd.read_csv(f"{TAB}/stage2_holter_weibull_recovery.csv")
    print(f"\nReference 24h completed >=60s Weibull shape k = {k_ref:.4f} (n={len(ref_durs)})")
    print(w2[w2["strategy"] == "bridge60s_min60s"].to_string(index=False))

if __name__ == "__main__":
    main()
