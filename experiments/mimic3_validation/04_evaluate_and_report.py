"""Phase 2 & 3: Evaluate all 4 frozen detectors on the 45-patient Bashar cohort + temporal decoding."""
import os, sys, glob, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
PRED_DIR = f"{BASE}/predictions"
TAB_DIR = f"{BASE}/tables"
os.makedirs(TAB_DIR, exist_ok=True)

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

def overlap_sec(ivs_a, ivs_b):
    tot = 0.0
    for a0, a1 in ivs_a:
        for b0, b1 in ivs_b:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                tot += (hi - lo)
    return tot

def decode_intervals(df_det, strategy="raw"):
    """Convert window predictions into merged AF intervals [start_sec, end_sec] per block."""
    # strategy: raw | min60s | bridge30s | bridge60s_min60s
    gap_tol = 30.0 if "bridge30s" in strategy else (60.0 if "bridge60s" in strategy else 0.0)
    min_dur = 60.0 if "min60s" in strategy else 0.0
    decoded = []
    for _, block in df_det[df_det["usable"]].groupby("block_idx"):
        known = merge_intervals(list(zip(block["start_sec"], block["end_sec"])))
        positive = block[block["pred"] == 1]
        intervals = list(zip(positive["start_sec"], positive["end_sec"]))
        for lo, hi in known:
            runs = merge_intervals([(a, b) for a, b in intervals if lo <= a and b <= hi],
                                   gap_tol=gap_tol)
            decoded.extend((a, b) for a, b in runs if b - a >= min_dur)
    return sorted(decoded)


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

def main():
    rdf = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
    mismatched_subjects = rdf.loc[rdf["id_mismatch"].fillna(False), "subject_id"]
    rdf = rdf[rdf["found"] & ~rdf["subject_id"].isin(mismatched_subjects)]
    pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
    if not pqs:
        print("No prediction parquets found.")
        return
    preds = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)
    detectors = sorted(preds["detector"].unique())
    strategies = ["raw", "min60s", "bridge30s", "bridge60s_min60s"]

    # Map record metadata
    rec_map = {r.wf_filename: r for r in rdf.itertuples(index=False)}

    eval_rows = []
    timing_rows = []
    timeline_rows = []

    for det in detectors:
        d_sub = preds[preds["detector"] == det]
        for strat in strategies:
            pat_stats = {}
            # Window-level arrays for AUROC/AUPRC on verified AF+ intervals vs AF- records
            y_true_w, y_prob_w = [], []
            for wf, g_wf in d_sub.groupby("wf_filename"):
                if wf not in rec_map:
                    continue
                r = rec_map[wf]
                sid = int(r.subject_id)
                st = pat_stats.setdefault(sid, {
                    "af_usable_s": 0.0, "af_tp_s": 0.0, "af_false_int": 0,
                    "neg_usable_s": 0.0, "neg_fp_s": 0.0, "neg_false_ep": 0
                })
                pred_ivs = decode_intervals(g_wf, strategy=strat)
                usable_ivs = merge_intervals([(float(x.start_sec), float(x.end_sec)) for x in g_wf[g_wf["usable"]].itertuples(index=False)])

                # Store raw/decoded timeline summary per record
                if strat in ("raw", "bridge60s_min60s"):
                    tot_u = sum(b - a for a, b in usable_ivs)
                    tot_af = sum(b - a for a, b in pred_ivs)
                    bur = (tot_af / tot_u) if tot_u > 0 else np.nan
                    # Charitos density only on single contiguous usable span if mixed
                    timeline_rows.append({
                        "detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf,
                        "af_status": int(r.af_status), "usable_h": tot_u / 3600.0,
                        "pred_af_h": tot_af / 3600.0, "pred_burden": bur,
                        "n_pred_episodes": len(pred_ivs),
                        "longest_pred_h": max((b - a for a, b in pred_ivs), default=0.0) / 3600.0
                    })

                if r.af_status == 1 and r.has_af_ann:
                    ann_iv = [(float(r.onset_sec), float(r.offset_sec))]
                    u_in_ann = overlap_sec(usable_ivs, ann_iv)
                    tp_in_ann = overlap_sec(pred_ivs, ann_iv)
                    st["af_usable_s"] += u_in_ann
                    st["af_tp_s"] += tp_in_ann
                    # False interruptions inside annotated AF: count gaps between predicted AF episodes strictly inside ann_iv
                    in_ann_preds = []
                    for a, b in pred_ivs:
                        lo, hi = max(a, r.onset_sec), min(b, r.offset_sec)
                        if hi > lo:
                            in_ann_preds.append((lo, hi))
                    n_int = max(0, len(in_ann_preds) - 1) if in_ann_preds else 0
                    st["af_false_int"] += n_int

                    # Onset/offset error for raw or decoded when not boundary-censored
                    if in_ann_preds:
                        first_on, last_off = in_ann_preds[0][0], in_ann_preds[-1][1]
                        if not r.ann_touches_start:
                            timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "onset", "err_sec": first_on - r.onset_sec, "abs_err_sec": abs(first_on - r.onset_sec)})
                        if not r.ann_touches_end:
                            timing_rows.append({"detector": det, "strategy": strat, "subject_id": sid, "wf_filename": wf, "boundary": "offset", "err_sec": last_off - r.offset_sec, "abs_err_sec": abs(last_off - r.offset_sec)})

                    if strat == "raw":
                        g_u = g_wf[g_wf["usable"]]
                        m_in = (g_u["start_sec"] >= r.onset_sec) & (g_u["end_sec"] <= r.offset_sec)
                        if m_in.any():
                            y_true_w.extend([1] * int(m_in.sum()))
                            y_prob_w.extend(g_u.loc[m_in, "proba"].tolist())

                elif r.af_status == 0:
                    u_neg = sum(b - a for a, b in usable_ivs)
                    fp_neg = overlap_sec(pred_ivs, usable_ivs)
                    st["neg_usable_s"] += u_neg
                    st["neg_fp_s"] += fp_neg
                    st["neg_false_ep"] += len(pred_ivs)
                    if strat == "raw":
                        g_u = g_wf[g_wf["usable"]]
                        if len(g_u) > 0:
                            y_true_w.extend([0] * len(g_u))
                            y_prob_w.extend(g_u["proba"].tolist())

            # Compute patient-weighted and exposure-weighted CIs
            af_pats = [v for v in pat_stats.values() if v["af_usable_s"] > 0]
            neg_pats = [v for v in pat_stats.values() if v["neg_usable_s"] > 0]

            sens_vals = [v["af_tp_s"] / v["af_usable_s"] for v in af_pats]
            sens_w = [v["af_usable_s"] for v in af_pats]
            fint_vals = [v["af_false_int"] / (v["af_usable_s"] / 3600.0) for v in af_pats]

            spec_vals = [1.0 - (v["neg_fp_s"] / v["neg_usable_s"]) for v in neg_pats]
            spec_w = [v["neg_usable_s"] for v in neg_pats]
            fep_vals = [v["neg_false_ep"] / (v["neg_usable_s"] / 3600.0) for v in neg_pats]

            s_pw, s_pw_lo, s_pw_hi = patient_bootstrap_ci(sens_vals)
            s_ew, s_ew_lo, s_ew_hi = patient_bootstrap_ci(sens_vals, sens_w)
            fi_ew, fi_lo, fi_hi = patient_bootstrap_ci(fint_vals, sens_w)

            sp_pw, sp_pw_lo, sp_pw_hi = patient_bootstrap_ci(spec_vals)
            sp_ew, sp_ew_lo, sp_ew_hi = patient_bootstrap_ci(spec_vals, spec_w)
            fe_ew, fe_lo, fe_hi = patient_bootstrap_ci(fep_vals, spec_w)

            auroc = roc_auc_score(y_true_w, y_prob_w) if (strat == "raw" and len(set(y_true_w)) == 2) else np.nan
            auprc = average_precision_score(y_true_w, y_prob_w) if (strat == "raw" and len(set(y_true_w)) == 2) else np.nan

            eval_rows.append({
                "detector": det, "strategy": strat,
                "n_af_patients": len(af_pats), "n_neg_patients": len(neg_pats),
                "af_sens_pat_wt": s_pw, "af_sens_pat_lo": s_pw_lo, "af_sens_pat_hi": s_pw_hi,
                "af_sens_exp_wt": s_ew, "af_sens_exp_lo": s_ew_lo, "af_sens_exp_hi": s_ew_hi,
                "nonaf_spec_pat_wt": sp_pw, "nonaf_spec_pat_lo": sp_pw_lo, "nonaf_spec_pat_hi": sp_pw_hi,
                "nonaf_spec_exp_wt": sp_ew, "nonaf_spec_exp_lo": sp_ew_lo, "nonaf_spec_exp_hi": sp_ew_hi,
                "false_int_per_af_h": fi_ew, "false_int_lo": fi_lo, "false_int_hi": fi_hi,
                "false_ep_per_nonaf_h": fe_ew, "false_ep_lo": fe_lo, "false_ep_hi": fe_hi,
                "window_auroc": auroc, "window_auprc": auprc
            })

    edf = pd.DataFrame(eval_rows)
    tdf = pd.DataFrame(timing_rows)
    ldf = pd.DataFrame(timeline_rows)
    edf.to_csv(f"{TAB_DIR}/bashar_45_detector_evaluation.csv", index=False)
    tdf.to_csv(f"{TAB_DIR}/bashar_45_timing_errors.csv", index=False)
    ldf.to_csv(f"{TAB_DIR}/bashar_45_record_timelines.csv", index=False)
    print(edf.to_string(index=False))

if __name__ == "__main__":
    main()
