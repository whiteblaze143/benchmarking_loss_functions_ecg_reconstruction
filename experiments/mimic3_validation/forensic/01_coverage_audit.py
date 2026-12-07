"""Priority 1 & 2: Independent coverage reconstruction (physical ECG vs prediction availability)
and discontinuity decomposition across all 44 clean Bashar patients."""
import os, json
import numpy as np
import pandas as pd
import wfdb

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
FOR = f"{BASE}/forensic"
ECG_LEADS_PREF = ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"]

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

def main():
    rdf = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
    sdf = pd.read_csv(f"{BASE}/tables/bashar_45_segments_reconciled.csv")
    rdf_clean = rdf[rdf["found"] & (rdf["subject_id"] != 87275)].copy()

    # 1. Reconstruct physical ECG availability in integer sample coordinates directly from WFDB headers & samples
    phys_rows = []
    disc_rows = []

    for r in rdf_clean.itertuples(index=False):
        wf = r.wf_filename
        wf_pdir = r.wf_pdir
        rel_dir = f"{wf_pdir[:3]}/{wf_pdir}"
        fs = float(r.fs)
        sub_segs = sdf[(sdf["wf_filename"] == wf) & (~sdf["seg_name"].astype(str).str.endswith("_layout"))].sort_values("seg_idx")

        cur_samp = 0
        phys_blocks_samp = []
        cur_b = None
        null_gaps = 0
        no_ecg_gaps = 0
        flat_nan_sec = 0.0

        for s in sub_segs.itertuples(index=False):
            ns = int(s.n_samples)
            if s.is_null:
                null_gaps += 1
                if cur_b is not None:
                    phys_blocks_samp.append(cur_b)
                    cur_b = None
                cur_samp += ns
                continue
            if not s.has_ecg:
                no_ecg_gaps += 1
                if cur_b is not None:
                    phys_blocks_samp.append(cur_b)
                    cur_b = None
                cur_samp += ns
                continue
            # Check actual samples in 10s chunks for flatline/NaN
            try:
                hdr = wfdb.rdheader(f"{DATA_ROOT}/{rel_dir}/{s.seg_name}")
                ci = next((hdr.sig_name.index(ch) for ch in ECG_LEADS_PREF if ch in hdr.sig_name), None)
                if ci is not None:
                    rec = wfdb.rdrecord(f"{DATA_ROOT}/{rel_dir}/{s.seg_name}", channels=[ci])
                    x = rec.p_signal[:, 0]
                    w10 = int(round(10.0 * fs))
                    nw = len(x) // w10
                    for j in range(nw):
                        seg10 = x[j*w10:(j+1)*w10]
                        if np.isnan(seg10).mean() > 0.2 or np.std(np.nan_to_num(seg10)) <= 1e-6:
                            flat_nan_sec += 10.0
                if cur_b is None:
                    cur_b = [cur_samp, cur_samp + ns]
                else:
                    cur_b[1] = cur_samp + ns
            except Exception:
                if cur_b is not None:
                    phys_blocks_samp.append(cur_b)
                    cur_b = None
            cur_samp += ns
        if cur_b is not None:
            phys_blocks_samp.append(cur_b)

        phys_h = sum((b - a) / fs / 3600.0 for a, b in phys_blocks_samp)
        phys_rows.append({
            "subject_id": int(r.subject_id), "wf_filename": wf, "fs": fs,
            "total_samples": cur_samp, "header_h": cur_samp / fs / 3600.0,
            "phys_ecg_blocks": len(phys_blocks_samp), "phys_ecg_h": phys_h,
            "null_gap_count": null_gaps, "no_ecg_seg_count": no_ecg_gaps,
            "flat_nan_h": flat_nan_sec / 3600.0,
            "usable_phys_ecg_h": max(0.0, phys_h - flat_nan_sec / 3600.0)
        })

        # 2. Check detector prediction availability (ALL usable==True windows, both pred==0 and pred==1)
        pq = pd.read_parquet(f"{BASE}/predictions/{wf}.parquet")
        for det, gd in pq.groupby("detector"):
            u = gd[gd["usable"]].sort_values(["block_idx", "start_sec"])
            n_u_pos = int((u["pred"] == 1).sum())
            n_u_neg = int((u["pred"] == 0).sum())
            # Count gaps > 1.0s inside same block_idx vs across block_idx
            ivs_0 = merge_ivs([(float(x.start_sec), float(x.end_sec)) for x in u.itertuples(index=False)], gap_tol=0.0)
            ivs_1 = merge_ivs([(float(x.start_sec), float(x.end_sec)) for x in u.itertuples(index=False)], gap_tol=1.0)
            # Check small gaps between 0s and 1s (timestamp rounding / floating-point)
            fp_gaps = len(ivs_0) - len(ivs_1)
            # Check gaps inside same block_idx (> 1.0s) = quality/RR rejection/flatline
            within_blk_gaps = 0
            for b_id, gb in u.groupby("block_idx"):
                b_ivs = merge_ivs([(float(x.start_sec), float(x.end_sec)) for x in gb.itertuples(index=False)], gap_tol=1.0)
                within_blk_gaps += max(0, len(b_ivs) - 1)
            disc_rows.append({
                "wf_filename": wf, "detector": det,
                "usable_windows": len(u), "pred_pos_windows": n_u_pos, "pred_neg_windows": n_u_neg,
                "pred_avail_h": sum(b - a for a, b in ivs_1) / 3600.0,
                "pred_blocks_gap1s": len(ivs_1), "fp_rounding_gaps_le1s": fp_gaps,
                "within_phys_block_gaps_gt1s": within_blk_gaps,
                "cross_phys_block_gaps": max(0, len(ivs_1) - 1 - within_blk_gaps)
            })

    pdf = pd.DataFrame(phys_rows)
    ddf = pd.DataFrame(disc_rows)
    pdf.to_csv(f"{FOR}/physical_ecg_availability.csv", index=False)
    ddf.to_csv(f"{FOR}/prediction_availability_discontinuities.csv", index=False)

    print("=== PHYSICAL ECG AVAILABILITY (44 clean patients, 66 records) ===")
    print(f"Total header hours: {pdf['header_h'].sum():.2f} h | Physical ECG header hours: {pdf['phys_ecg_h'].sum():.2f} h | Flat/NaN excluded: {pdf['flat_nan_h'].sum():.2f} h | Usable physical ECG: {pdf['usable_phys_ecg_h'].sum():.2f} h")
    print(f"Null (~) segment gaps: {pdf['null_gap_count'].sum()} | Missing-ECG segment gaps: {pdf['no_ecg_seg_count'].sum()}")

    print("\n=== PREDICTION AVAILABILITY & DISCONTINUITY DECOMPOSITION ===")
    dsum = ddf.groupby("detector").agg(
        records=("wf_filename", "count"),
        usable_pos_win=("pred_pos_windows", "sum"),
        usable_neg_win=("pred_neg_windows", "sum"),
        pred_avail_h=("pred_avail_h", "sum"),
        total_blocks=("pred_blocks_gap1s", "sum"),
        fp_rounding_gaps=("fp_rounding_gaps_le1s", "sum"),
        within_phys_gaps=("within_phys_block_gaps_gt1s", "sum"),
        cross_phys_gaps=("cross_phys_block_gaps", "sum"),
    ).reset_index()
    print(dsum.to_string(index=False))

if __name__ == "__main__":
    main()
