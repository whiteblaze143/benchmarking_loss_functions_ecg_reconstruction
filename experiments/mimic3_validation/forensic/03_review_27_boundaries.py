"""Priority 4: Forensic review of all 27 candidate boundaries + +/-2 min & +/-15 min ECG/detector strips for the 7 interior boundaries."""
import os
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
FOR = f"{BASE}/forensic"
STRIP_DIR = f"{FOR}/boundary_strips"
os.makedirs(STRIP_DIR, exist_ok=True)

def bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(2, [lo / (0.5 * fs), min(hi / (0.5 * fs), 0.99)], btype="band")
    return filtfilt(b, a, np.nan_to_num(x, nan=0.0))

def main():
    tr = pd.read_csv(f"{FOR}/arnet2_boundary_match_trace.csv")
    rdf = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
    rec_map = {r.wf_filename: r for r in rdf.itertuples(index=False)}

    adj_rows = []
    for row in tr.itertuples(index=False):
        wf = row.recording
        r = rec_map[wf]
        ref = float(row.reference_seconds)
        btype = row.boundary
        pq = pd.read_parquet(f"{BASE}/predictions/{wf}.parquet")

        # Check all 4 detectors in [-120s, ref) and [ref, +120s]
        det_stats = {}
        for det in ["ArNet2", "ArNetECG", "ECGFounder_ZNorm_10s", "RR_GBDT_AutoQRS"]:
            gd = pq[(pq["detector"] == det) & pq["usable"]]
            pre = gd[(gd["end_sec"] > ref - 120) & (gd["start_sec"] < ref)]
            post = gd[(gd["end_sec"] > ref) & (gd["start_sec"] < ref + 120)]
            det_stats[f"{det}_pre_pos_frac"] = float((pre["pred"] == 1).mean()) if len(pre) else np.nan
            det_stats[f"{det}_post_pos_frac"] = float((post["pred"] == 1).mean()) if len(post) else np.nan

        # Classify boundary cause
        a2_pre = det_stats["ArNet2_pre_pos_frac"]
        a2_post = det_stats["ArNet2_post_pos_frac"]
        ae_pre = det_stats["ArNetECG_pre_pos_frac"]
        ae_post = det_stats["ArNetECG_post_pos_frac"]

        if not row.reference_inside_usable:
            if ref < 200.0 and btype == "onset":
                cat = "OUTSIDE_USABLE_RECORDING_START_OR_GAP"
            elif abs(r.header_duration_h * 3600.0 - ref) < 200.0 and btype == "offset":
                cat = "OUTSIDE_USABLE_RECORDING_END_OR_GAP"
            else:
                cat = "OUTSIDE_USABLE_PHYSICAL_OR_RR_GAP"
        else:
            if btype == "onset":
                if (pd.isna(a2_pre) or a2_pre >= 0.8) and a2_post >= 0.8:
                    cat = "AF_ALREADY_PRESENT_BEFORE_REF_ONSET"
                elif a2_pre <= 0.2 and a2_post >= 0.8:
                    cat = "VERIFIED_ONSET_TRANSITION"
                else:
                    cat = "INDETERMINATE_ONSET"
            else:
                if a2_pre >= 0.5 and (pd.isna(a2_post) or a2_post <= 0.5) and (ae_pre >= 0.5 and ae_post <= 0.5):
                    cat = "VERIFIED_OFFSET_TRANSITION"
                elif a2_pre <= 0.1 and a2_post <= 0.1 and ae_pre <= 0.1 and ae_post <= 0.1:
                    cat = "EARLIER_TERMINATION_OR_ANN_DISAGREEMENT"
                else:
                    cat = "INDETERMINATE_OFFSET"

        adj_rows.append({
            "subject_id": int(row.subject_id), "wf_filename": wf, "boundary": btype,
            "ref_sec": ref, "ref_inside_usable": bool(row.reference_inside_usable),
            "adjudication_category": cat, **det_stats
        })

        # Plot +/-2 min ECG strip & +/-15 min context for the 7 interior boundaries
        if row.reference_inside_usable:
            wf_pdir = wf.split("-")[0]
            rec_path = f"{DATA_ROOT}/{wf_pdir[:3]}/{wf_pdir}/{wf}"
            try:
                hdr = wfdb.rdheader(rec_path)
                fs = float(hdr.fs)
                s0_15 = max(0, int((ref - 900.0) * fs))
                s1_15 = min(int(hdr.sig_len), int((ref + 900.0) * fs))
                rec = wfdb.rdrecord(rec_path, sampfrom=s0_15, sampto=s1_15)
                sig_names = rec.sig_name or []
                ecg_chs = [c for c in sig_names if c in ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"]]

                fig, axes = plt.subplots(3, 1, figsize=(12, 8.0), gridspec_kw={"height_ratios": [1.0, 1.0, 1.1]})
                # Panel 1: +/- 15 min probability & rhythm context
                ax = axes[0]
                for det, col, yoff in [("ArNet2", "#1D4E89", 3), ("ArNetECG", "#059669", 2), ("ECGFounder_ZNorm_10s", "#DC2626", 1), ("RR_GBDT_AutoQRS", "#D97706", 0)]:
                    gd = pq[(pq["detector"] == det) & (pq["end_sec"] >= ref - 900) & (pq["start_sec"] <= ref + 900)]
                    for g in gd.itertuples(index=False):
                        c = "#9CA3AF" if not g.usable else (col if g.pred == 1 else "#E5E7EB")
                        ax.broken_barh([((g.start_sec - ref) / 60.0, (g.end_sec - g.start_sec) / 60.0)], (yoff - 0.3, 0.6), facecolors=c, edgecolors="none")
                ax.axvline(0.0, color="#111111", ls="--", lw=1.2)
                ax.set_yticks([0, 1, 2, 3])
                ax.set_yticklabels(["RR-GBDT", "ECGFounder", "ArNetECG", "ArNet2"], fontsize=8)
                ax.set_xlim(-15, 15)
                ax.set_xlabel("Minutes relative to reference boundary", fontsize=8.5)
                ax.set_title(f"Pt {int(row.subject_id):06d} | {btype.upper()} at {ref:.1f} s ({wf}) — ±15 min context (color=AF, light=non-AF, grey=unusable)", loc="left", fontsize=9.5, fontweight="bold")

                # Panel 2: Unfiltered vs filtered primary ECG lead around +/- 30 s (readable beats!)
                ci = sig_names.index(ecg_chs[0]) if ecg_chs else 0
                raw_15 = rec.p_signal[:, ci]
                filt_15 = bandpass(raw_15, fs)
                s_ref_rel = int(ref * fs) - s0_15
                w30 = int(30 * fs)
                lo30 = max(0, s_ref_rel - w30)
                hi30 = min(len(raw_15), s_ref_rel + w30)
                t30 = (np.arange(lo30, hi30) + s0_15) / fs - ref

                axes[1].plot(t30, raw_15[lo30:hi30], lw=0.7, color="#374151", label=f"Raw {ecg_chs[0]}")
                axes[1].axvline(0.0, color="#DC2626", ls="--", lw=1.1)
                axes[1].set_xlim(-30, 30)
                axes[1].set_ylabel("mV (raw)", fontsize=8)
                axes[1].set_title("±30 s unfiltered ECG around reference boundary", loc="left", fontsize=8.5)

                axes[2].plot(t30, filt_15[lo30:hi30], lw=0.75, color="#1D4E89", label=f"Filtered {ecg_chs[0]} (0.5-40 Hz)")
                axes[2].axvline(0.0, color="#DC2626", ls="--", lw=1.1)
                axes[2].set_xlim(-30, 30)
                axes[2].set_ylabel("mV (filtered)", fontsize=8)
                axes[2].set_xlabel("Seconds relative to reference boundary", fontsize=8.5)
                axes[2].set_title("±30 s bandpass-filtered ECG (0.5–40 Hz)", loc="left", fontsize=8.5)

                plt.tight_layout()
                plt.savefig(f"{STRIP_DIR}/interior_{int(row.subject_id):06d}_{btype}_{int(round(ref))}s.png", dpi=160)
                plt.close()
            except Exception as e:
                print(f"Plot warn {wf}: {e}")

    adf = pd.DataFrame(adj_rows)
    adf.to_csv(f"{FOR}/boundary_27_adjudication.csv", index=False)
    print("=== 27 BOUNDARY ADJUDICATION SUMMARY ===")
    print(adf.groupby(["ref_inside_usable", "boundary", "adjudication_category"]).size().to_string())
    print("\n=== 7 INTERIOR BOUNDARIES DETAIL ===")
    print(adf[adf["ref_inside_usable"]][["subject_id", "boundary", "ref_sec", "adjudication_category", "ArNet2_pre_pos_frac", "ArNet2_post_pos_frac", "ArNetECG_pre_pos_frac", "ArNetECG_post_pos_frac"]].to_string(index=False))

if __name__ == "__main__":
    main()
