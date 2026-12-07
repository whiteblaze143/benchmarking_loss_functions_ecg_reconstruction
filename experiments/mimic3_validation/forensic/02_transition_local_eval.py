"""Priority 3: Transition-local one-to-one boundary matching (independent of max-overlap episode matcher)."""
import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
FOR = f"{BASE}/forensic"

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

def extract_observable_transitions(df_det, strategy="bridge60s_min60s", edge_margin_s=1.0):
    """Extract AF onset (non-AF -> AF) and offset (AF -> non-AF) transitions strictly interior to usable coverage."""
    gap_tol = 60.0 if "bridge60s" in strategy else (30.0 if "bridge30s" in strategy else 0.0)
    min_dur = 60.0 if "min60s" in strategy else 0.0
    if df_det.empty:
        return [], [], []
    u = df_det[df_det["usable"]].sort_values(["block_idx", "start_sec"])
    u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)]

    onsets, offsets = [], []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp:
            continue
        m = merge_ivs(sp, gap_tol=gap_tol)
        if min_dur > 0:
            m = [(a, b) for a, b in m if (b - a) >= min_dur]
        for a, b in m:
            # Observable non-AF before 'a' inside same usable block [u0, u1]
            if a > u0 + edge_margin_s:
                onsets.append(a)
            # Observable non-AF after 'b' inside same usable block [u0, u1]
            if b < u1 - edge_margin_s:
                offsets.append(b)
    return sorted(onsets), sorted(offsets), u_ivs

def match_1to1(refs, preds, tol_s):
    """Optimal 1-to-1 matching within |pred - ref| <= tol_s."""
    if not refs or not preds:
        return [], list(range(len(refs))), list(range(len(preds)))
    cost = np.full((len(refs), len(preds)), 1e12, dtype=float)
    for i, r in enumerate(refs):
        for j, p in enumerate(preds):
            d = abs(p - r)
            if d <= tol_s:
                cost[i, j] = d
    ri, ci = linear_sum_assignment(cost)
    matches = []
    used_r, used_p = set(), set()
    for i, j in zip(ri, ci):
        if cost[i, j] <= tol_s:
            matches.append((i, j, preds[j] - refs[i]))
            used_r.add(i); used_p.add(j)
    un_r = [i for i in range(len(refs)) if i not in used_r]
    un_p = [j for j in range(len(preds)) if j not in used_p]
    return matches, un_r, un_p

def main():
    rdf = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
    rdf_clean = rdf[rdf["found"] & (rdf["subject_id"] != 87275)].copy()
    # Deduplicate subject 68956 slot 2 (not AF-annotated anyway)
    ann_recs = rdf_clean[rdf_clean["has_af_ann"]].copy()

    tols = [10.0, 30.0, 60.0, 120.0, 300.0]
    summary_rows = []
    detail_rows = []

    for det in ["ArNet2", "ArNetECG", "ECGFounder_ZNorm_10s", "RR_GBDT_AutoQRS"]:
        for strat in ["raw", "bridge60s_min60s"]:
            # Gather all candidate non-edge reference transitions and check if interior to detector's usable mask
            ref_by_rec = {}
            pred_by_rec = {}
            for r in ann_recs.itertuples(index=False):
                wf = r.wf_filename
                pq = pd.read_parquet(f"{BASE}/predictions/{wf}.parquet")
                gd = pq[pq["detector"] == det]
                ons_p, off_p, u_ivs = extract_observable_transitions(gd, strat)
                pred_by_rec[wf] = {"onset": ons_p, "offset": off_p}
                refs_ons = [] if r.ann_touches_start else [float(r.onset_sec)]
                refs_off = [] if r.ann_touches_end else [float(r.offset_sec)]
                ref_by_rec[wf] = {
                    "onset": [(t, any(a + 1.0 < t < b - 1.0 for a, b in u_ivs)) for t in refs_ons],
                    "offset": [(t, any(a + 1.0 < t < b - 1.0 for a, b in u_ivs)) for t in refs_off],
                    "subject_id": int(r.subject_id)
                }

            for tol in tols:
                for btype in ["onset", "offset"]:
                    n_ref_all = 0
                    n_ref_obs = 0
                    matched_errs = []
                    matched_obs_errs = []
                    n_pred_tot = 0
                    for wf, rinfo in ref_by_rec.items():
                        refs_raw = [t for t, _ in rinfo[btype]]
                        refs_obs_flag = [obs for _, obs in rinfo[btype]]
                        preds = pred_by_rec[wf][btype]
                        n_ref_all += len(refs_raw)
                        n_ref_obs += sum(refs_obs_flag)
                        n_pred_tot += len(preds)
                        matches, un_r, _ = match_1to1(refs_raw, preds, tol)
                        for i, j, err in matches:
                            matched_errs.append(err)
                            if refs_obs_flag[i]:
                                matched_obs_errs.append(err)
                            if tol == 300.0:
                                detail_rows.append({
                                    "detector": det, "strategy": strat, "subject_id": rinfo["subject_id"],
                                    "wf_filename": wf, "boundary": btype, "ref_sec": refs_raw[i],
                                    "ref_interior_usable": refs_obs_flag[i], "matched_300s": True,
                                    "pred_sec": preds[j], "signed_err_s": err
                                })
                        if tol == 300.0:
                            for i in un_r:
                                detail_rows.append({
                                    "detector": det, "strategy": strat, "subject_id": rinfo["subject_id"],
                                    "wf_filename": wf, "boundary": btype, "ref_sec": refs_raw[i],
                                    "ref_interior_usable": refs_obs_flag[i], "matched_300s": False,
                                    "pred_sec": np.nan, "signed_err_s": np.nan
                                })

                    errs = np.array(matched_errs, dtype=float)
                    summary_rows.append({
                        "detector": det, "strategy": strat, "tol_s": int(tol), "boundary": btype,
                        "ref_candidates": n_ref_all, "ref_interior_usable": n_ref_obs,
                        "matched_all": len(errs), "matched_interior": len(matched_obs_errs),
                        "sens_interior": (len(matched_obs_errs) / n_ref_obs) if n_ref_obs > 0 else np.nan,
                        "signed_bias_s": float(np.mean(errs)) if len(errs) else np.nan,
                        "mae_s": float(np.mean(np.abs(errs))) if len(errs) else np.nan,
                        "median_abs_s": float(np.median(np.abs(errs))) if len(errs) else np.nan,
                        "pred_transitions_in_af_recs": n_pred_tot
                    })

    sdf = pd.DataFrame(summary_rows)
    ddf = pd.DataFrame(detail_rows)
    sdf.to_csv(f"{FOR}/transition_local_summary.csv", index=False)
    ddf.to_csv(f"{FOR}/transition_local_matches_300s.csv", index=False)
    print("=== TRANSITION-LOCAL MATCHING SUMMARY (bridge60s_min60s) ===")
    print(sdf[sdf["strategy"] == "bridge60s_min60s"].to_string(index=False))
    print("\n=== 300s MATCHES FOR ArNet2 (bridge60s_min60s) ===")
    print(ddf[(ddf["detector"] == "ArNet2") & (ddf["strategy"] == "bridge60s_min60s")].to_string(index=False))

if __name__ == "__main__":
    main()
