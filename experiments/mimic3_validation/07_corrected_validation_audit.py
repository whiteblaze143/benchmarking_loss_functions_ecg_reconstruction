import os, sys, glob, json
import numpy as np
import pandas as pd
import wfdb
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
PRED_DIR = f"{BASE}/predictions"
TAB = f"{BASE}/tables"
FIG = f"{BASE}/figures"

def merge_intervals(ivs, gap_tol=0.0):
    if not ivs:
        return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(float(a), float(b)) for a, b in out]

def intersect_intervals(ivs_a, ivs_b):
    out = []
    i, j = 0, 0
    while i < len(ivs_a) and j < len(ivs_b):
        lo = max(ivs_a[i][0], ivs_b[j][0])
        hi = min(ivs_a[i][1], ivs_b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if ivs_a[i][1] < ivs_b[j][1]:
            i += 1
        else:
            j += 1
    return out

def overlap_sec(ivs_a, ivs_b):
    return sum(b - a for a, b in intersect_intervals(ivs_a, ivs_b))

def subtract_intervals(ivs_a, ivs_b):
    res = list(ivs_a)
    for b0, b1 in ivs_b:
        nxt = []
        for a0, a1 in res:
            if b1 <= a0 or b0 >= a1:
                nxt.append((a0, a1))
            else:
                if b0 > a0:
                    nxt.append((a0, b0))
                if b1 < a1:
                    nxt.append((b1, a1))
        res = nxt
    return res

def decode_strict_within_usable(df_det, strategy="raw"):
    """Bridge gaps ONLY within contiguous usable==True ECG sub-blocks (never across unknown/null gaps)."""
    gap_tol = 30.0 if "bridge30s" in strategy else (60.0 if "bridge60s" in strategy else 0.0)
    min_dur = 60.0 if "min60s" in strategy else 0.0
    if df_det.empty:
        return [], []
    # Identify contiguous usable sub-blocks (tolerance 1.0s between consecutive usable windows in same block_idx)
    u = df_det[df_det["usable"]].sort_values(["block_idx", "start_sec"])
    usable_ivs = merge_intervals([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=0.0)
    # Positive windows grouped per usable sub-block
    pos = u[u["pred"] == 1]
    pos_ivs = [(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)]
    # Restrict bridging to within each usable_iv so we NEVER bridge across unknown/missing ECG!
    decoded = []
    for u0, u1 in usable_ivs:
        sub_pos = [(max(a, u0), min(b, u1)) for a, b in pos_ivs if b > u0 and a < u1]
        if not sub_pos:
            continue
        merged = merge_intervals(sub_pos, gap_tol=gap_tol)
        if min_dur > 0:
            merged = [(a, b) for a, b in merged if (b - a) >= min_dur]
        decoded.extend(merged)
    return decoded, usable_ivs

def patient_bootstrap_ci(vals, weights=None, n_boot=1000, seed=42):
    arr = np.asarray(vals, dtype=float)
    ok = np.isfinite(arr)
    arr = arr[ok]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    w = np.ones_like(arr) if weights is None else np.asarray(weights, dtype=float)[ok]
    w = w / np.sum(w)
    est = float(np.sum(w * arr))
    rng = np.random.RandomState(seed)
    boots = []
    n = len(arr)
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        bw = w[idx]
        if bw.sum() > 0:
            boots.append(float(np.sum(bw * arr[idx]) / bw.sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return est, float(lo), float(hi)

def run_audit():
    rdf = pd.read_csv(f"{TAB}/bashar_45_records_reconciled.csv")
    mismatched_subjects = rdf.loc[rdf["id_mismatch"].fillna(False), "subject_id"]
    # Exclude mismatched workbook subject 87275
    rdf_clean = rdf[rdf["found"] & ~rdf["subject_id"].isin(mismatched_subjects)].copy()
    print(f"Clean cohort (excluding mismatched 87275): {rdf_clean['subject_id'].nunique()} patients ({rdf_clean[rdf_clean['af_status']==1]['subject_id'].nunique()} AF+, {rdf_clean[rdf_clean['af_status']==0]['subject_id'].nunique()} AF-)")

    # Assign each overlap to the earliest recording on the absolute patient clock.
    dedup_keep = {}
    for _, records in rdf_clean.groupby("subject_id"):
        if records[["start_dt", "end_dt"]].isna().any().any():
            raise ValueError("A validation recording has no absolute clock")
        union_end = None
        records = records.assign(start_dt=pd.to_datetime(records["start_dt"]),
                                 end_dt=pd.to_datetime(records["end_dt"]))
        for r in records.sort_values(["start_dt", "wf_filename"]).itertuples(index=False):
            stop = (r.end_dt - r.start_dt).total_seconds()
            start = max(0.0, (union_end - r.start_dt).total_seconds()) if union_end is not None else 0.0
            dedup_keep[r.wf_filename] = [(start, stop)] if start < stop else []
            union_end = max(union_end, r.end_dt) if union_end is not None else r.end_dt

    union_clean_h = sum(sum(b - a for a, b in v) for v in dedup_keep.values()) / 3600.0
    print(f"Deduplicated physical recording union (excl. 87275): {union_clean_h:.2f} h")

    pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
    preds = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)
    preds = preds[preds["wf_filename"].isin(dedup_keep)].copy()
    detectors = sorted(preds["detector"].unique())

    # Precompute usable_ivs and decoded intervals per (detector, strategy, wf) clipped to dedup_keep
    decoded_cache = {}
    usable_native = {}
    for det in detectors:
        d_sub = preds[preds["detector"] == det]
        for wf, g_wf in d_sub.groupby("wf_filename"):
            dk = dedup_keep[wf]
            for strat in ["raw", "min60s", "bridge30s", "bridge60s_min60s"]:
                dec, u_ivs = decode_strict_within_usable(g_wf, strat)
                dec_c = intersect_intervals(merge_intervals(dec), dk)
                u_c = intersect_intervals(merge_intervals(u_ivs), dk)
                decoded_cache[(det, strat, wf)] = dec_c
                if strat == "raw":
                    usable_native[(det, wf)] = u_c

    # Common observation mask = intersection of usable_native across ALL 4 detectors per wf
    common_mask = {}
    for wf in dedup_keep:
        cm = dedup_keep[wf]
        for det in detectors:
            cm = intersect_intervals(cm, usable_native.get((det, wf), []))
        common_mask[wf] = cm

    common_h = sum(sum(b - a for a, b in v) for v in common_mask.values()) / 3600.0
    print(f"Common 4-detector usable mask: {common_h:.2f} h")
    for det in detectors:
        nh = sum(sum(b - a for a, b in usable_native.get((det, wf), [])) for wf in dedup_keep) / 3600.0
        print(f"  {det} native deduplicated usable ECG: {nh:.2f} h (<= {union_clean_h:.2f} h)")

    # Evaluate on BOTH native and common masks, plus fragmentation decomposition + 1-to-1 boundary matching
    rec_map = {r.wf_filename: r for r in rdf_clean.itertuples(index=False)}
    eval_rows = []
    timing_rows = []
    frag_rows = []

    for mask_mode in ["native", "common"]:
        for det in detectors:
            for strat in ["raw", "bridge30s", "min60s", "bridge60s_min60s"]:
                pat_stats = {}
                y_true_w, y_prob_w = [], []
                for wf, r in rec_map.items():
                    sid = int(r.subject_id)
                    st = pat_stats.setdefault(sid, {
                        "af_u": 0.0, "af_tp": 0.0, "int_pred_nonaf": 0, "int_gap": 0,
                        "neg_u": 0.0, "neg_fp": 0.0, "neg_ep": 0
                    })
                    u_mask = usable_native.get((det, wf), []) if mask_mode == "native" else common_mask[wf]
                    pred_ivs = intersect_intervals(decoded_cache.get((det, strat, wf), []), u_mask)

                    if r.af_status == 1 and r.has_af_ann:
                        ann_iv = [(float(r.onset_sec), float(r.offset_sec))]
                        u_ann = intersect_intervals(u_mask, ann_iv)
                        tp_ivs = intersect_intervals(pred_ivs, u_ann)
                        st["af_u"] += sum(b - a for a, b in u_ann)
                        st["af_tp"] += sum(b - a for a, b in tp_ivs)

                        # Fragmentation decomposition inside annotated AF:
                        # Any gap between consecutive tp_ivs: is it inside u_ann (predicted non-AF) or contains missing/unusable time?
                        for k in range(len(tp_ivs) - 1):
                            g0, g1 = tp_ivs[k][1], tp_ivs[k + 1][0]
                            if any(a <= g0 and g1 <= b for a, b in u_ann):
                                st["int_pred_nonaf"] += 1
                            else:
                                st["int_gap"] += 1

                        # 1-to-1 episode matching for onset/offset boundary error (native mask)
                        if mask_mode == "native":
                            # Select single predicted episode with max overlap with ann_iv
                            best_ep = None
                            best_ov = 0.0
                            for a, b in pred_ivs:
                                ov = overlap_sec([(a, b)], ann_iv)
                                if ov > best_ov:
                                    best_ov = ov
                                    best_ep = (a, b)
                            if not r.ann_touches_start:
                                if best_ep is not None and any(a < best_ep[0] < b for a, b in u_mask):
                                    err = best_ep[0] - r.onset_sec
                                    timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "onset", "matched": True, "signed_err_s": err, "abs_err_s": abs(err)})
                                else:
                                    timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "onset", "matched": False, "signed_err_s": np.nan, "abs_err_s": np.nan})
                            if not r.ann_touches_end:
                                if best_ep is not None and any(a < best_ep[1] < b for a, b in u_mask):
                                    err = best_ep[1] - r.offset_sec
                                    timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "offset", "matched": True, "signed_err_s": err, "abs_err_s": abs(err)})
                                else:
                                    timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "offset", "matched": False, "signed_err_s": np.nan, "abs_err_s": np.nan})

                    elif r.af_status == 0:
                        st["neg_u"] += sum(b - a for a, b in u_mask)
                        st["neg_fp"] += overlap_sec(pred_ivs, u_mask)
                        st["neg_ep"] += len(pred_ivs)

                af_p = [v for v in pat_stats.values() if v["af_u"] > 0]
                neg_p = [v for v in pat_stats.values() if v["neg_u"] > 0]
                sv = [v["af_tp"] / v["af_u"] for v in af_p]
                sw = [v["af_u"] for v in af_p]
                spv = [1.0 - v["neg_fp"] / v["neg_u"] for v in neg_p]
                spw = [v["neg_u"] for v in neg_p]
                fi_pred = [v["int_pred_nonaf"] / (v["af_u"] / 3600.0) for v in af_p]
                fi_gap = [v["int_gap"] / (v["af_u"] / 3600.0) for v in af_p]
                fep = [v["neg_ep"] / (v["neg_u"] / 3600.0) for v in neg_p]

                s_pw, s_pw_l, s_pw_h = patient_bootstrap_ci(sv)
                s_ew, s_ew_l, s_ew_h = patient_bootstrap_ci(sv, sw)
                sp_pw, sp_pw_l, sp_pw_h = patient_bootstrap_ci(spv)
                sp_ew, sp_ew_l, sp_ew_h = patient_bootstrap_ci(spv, spw)
                fp_ew, fp_l, fp_h = patient_bootstrap_ci(fi_pred, sw)
                fg_ew, _, _ = patient_bootstrap_ci(fi_gap, sw)
                fe_ew, fe_l, fe_h = patient_bootstrap_ci(fep, spw)

                eval_rows.append({
                    "mask_mode": mask_mode, "detector": det, "strategy": strat,
                    "n_af_pts": len(af_p), "n_neg_pts": len(neg_p),
                    "af_sens_pat": s_pw, "af_sens_pat_lo": s_pw_l, "af_sens_pat_hi": s_pw_h,
                    "af_sens_exp": s_ew,
                    "nonaf_spec_pat": sp_pw, "nonaf_spec_pat_lo": sp_pw_l, "nonaf_spec_pat_hi": sp_pw_h,
                    "nonaf_spec_exp": sp_ew,
                    "int_pred_nonaf_per_h": fp_ew, "int_pred_lo": fp_l, "int_pred_hi": fp_h,
                    "int_gap_per_h": fg_ew,
                    "false_ep_per_nonaf_h": fe_ew, "false_ep_lo": fe_l, "false_ep_hi": fe_h
                })

    edf = pd.DataFrame(eval_rows)
    edf.to_csv(f"{TAB}/stage1_corrected_detector_eval.csv", index=False)
    print("\n=== CORRECTED EVALUATION (Native vs Common Mask, Bridge Strictly Within Usable ECG) ===")
    print(edf[edf["strategy"].isin(["raw", "bridge60s_min60s"])].to_string(index=False))

    tdf = pd.DataFrame(timing_rows)
    tdf.to_csv(f"{TAB}/stage1_1to1_timing_errors.csv", index=False)
    tsum = tdf.groupby(["detector", "strategy", "boundary"]).agg(
        total_ref=("matched", "count"),
        unmatched=("matched", lambda s: int((~s).sum())),
        signed_median_s=("signed_err_s", "median"),
        mae_s=("abs_err_s", "mean"),
        median_abs_s=("abs_err_s", "median"),
        p90_abs_s=("abs_err_s", lambda s: np.nanpercentile(s.dropna(), 90) if s.notna().any() else np.nan),
        max_abs_s=("abs_err_s", "max"),
    ).reset_index()
    tsum.to_csv(f"{TAB}/stage1_1to1_timing_summary.csv", index=False)
    print("\n=== 1-TO-1 TIMING ERROR SUMMARY (raw & bridge60s_min60s) ===")
    print(tsum[tsum["strategy"].isin(["raw", "bridge60s_min60s"])].to_string(index=False))

    # Read only the requested ten-second strips from each master recording.
    fig, axes = plt.subplots(4, 2, figsize=(13, 8.5))
    cases = [
        ("p004490-2151-01-07-12-36", [6.10, 6.50, 7.50, 8.80]),
        ("p014079-2182-09-24-13-41", [2.0, 50.0, 120.0, 200.0]),
    ]
    for col, (wf, hours) in enumerate(cases):
        patient = wf.split("-")[0]
        path = f"{DATA_ROOT}/{patient[:3]}/{patient}/{wf}"
        header = wfdb.rdheader(path, rd_segments=True)
        fs = header.fs
        for ax, hr in zip(axes[:, col], hours):
            start = round(hr * 3600 * fs)
            record = wfdb.rdrecord(path, sampfrom=start, sampto=start + round(10 * fs),
                                   channel_names=["II"])
            if record.p_signal is not None and "II" in record.sig_name:
                ecg = record.p_signal[:, record.sig_name.index("II")]
                ax.plot(np.arange(len(ecg)) / fs, ecg, lw=0.8, color="#111827")
            else:
                ax.text(0.5, 0.5, "Lead II unavailable", transform=ax.transAxes, ha="center")
            ax.set_title(f"Patient {patient[1:]} at {hr:.2f} h", loc="left", fontsize=9)
            ax.set_ylabel("mV")
            ax.set_xlim(0, 10)
        axes[-1, col].set_xlabel("Seconds (10-s Lead II strip)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig3_ecg_strips_004490_014079.png", dpi=200)
    plt.close()
    print("Saved fig3_ecg_strips_004490_014079.png")

if __name__ == "__main__":
    run_audit()
