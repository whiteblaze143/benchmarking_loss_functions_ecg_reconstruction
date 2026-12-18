#!/home/mithunmanivannan/.venv/bin/python3
"""
Zenodo v6 (10.5281/zenodo.23921320) Viability Audit — Step 1:
Physiological & Waveform Verification of the AF-label mapping (0 = non-AF, 1 = AF),
structural alignment check, NaN-annotation inspection, RR irregularity separation,
and 500-Hz ECG strip + onset/offset transition visualization.
"""
import os
from pathlib import Path
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "experiments/zenodo_v6_viability_audit"
RES = AUDIT / "results"
FIG = AUDIT / "figures"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "viability_audit_local"
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FS = 500.0
SOS_BP = butter(4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def read_1d_h5(ds) -> np.ndarray:
    arr = np.asarray(ds[()], dtype=np.float64)
    return arr.ravel()


def read_ecg_slice(ds, i0: int, i1: int) -> np.ndarray:
    n_tot = max(ds.shape)
    i0c = max(0, int(i0))
    i1c = min(n_tot, int(i1))
    if ds.ndim == 2:
        if ds.shape[0] == 1:
            return np.asarray(ds[0, i0c:i1c], dtype=np.float64)
        else:
            return np.asarray(ds[i0c:i1c, 0], dtype=np.float64)
    return np.asarray(ds[i0c:i1c], dtype=np.float64)


def clean_bandpass(x: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    if fin.sum() < 100:
        return x
    if not fin.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[fin], x[fin])
    return sosfiltfilt(SOS_BP, x - np.median(x))


def extract_window_metrics(rr_win: np.ndarray) -> dict:
    rr_ms = rr_win * 1000.0
    d_rr = np.diff(rr_ms)
    rmssd = float(np.sqrt(np.mean(d_rr ** 2)))
    sd = float(np.std(rr_win, ddof=1))
    mean_rr = float(np.mean(rr_win))
    med_rr_ms = float(np.median(rr_ms))
    iqr_drr = float(np.percentile(np.abs(d_rr), 75) - np.percentile(np.abs(d_rr), 25))
    return {
        "rr_rmssd_ms": rmssd,
        "rr_cv": sd / mean_rr,
        "drr_iqr_over_med": iqr_drr / med_rr_ms,
        "pnn50": float(np.mean(np.abs(d_rr) > 50.0)),
        "mean_hr_bpm": 60.0 / mean_rr,
    }


def main():
    mat_files = sorted(ZDIR.glob("*_ECG.mat"))
    assert len(mat_files) == 39, f"Expected 39 *_ECG.mat files in {ZDIR}, found {len(mat_files)}"

    pt_rows = []
    win_rows = []
    nan_details = []
    strip_candidates = {}  # subj -> dict with clean0, clean1, onsets, offsets, nan_idx

    for fpath in mat_files:
        sid = fpath.name.split("_")[0]
        with h5py.File(fpath, "r") as f:
            ecg_ds = f["ECG"]
            n_ecg = int(max(ecg_ds.shape))
            qrs = read_1d_h5(f["QRSindex"])
            rr = read_1d_h5(f["rr"])
            ann = read_1d_h5(f["AF_annotation"])

            assert len(ann) == len(rr) == len(qrs) - 1, f"Length mismatch in {sid}"
            assert np.all(np.isfinite(qrs)) and np.all(np.diff(qrs) > 0), f"Non-increasing QRS in {sid}"

            dqrs_sec = np.diff(qrs) / FS
            diff_rr = np.abs(dqrs_sec - rr)
            n_0 = int(np.sum(ann == 0.0))
            n_1 = int(np.sum(ann == 1.0))
            n_nan = int(np.sum(np.isnan(ann)))
            n_other = int(len(ann) - n_0 - n_1 - n_nan)

            if n_nan > 0:
                nan_pos = np.where(np.isnan(ann))[0]
                for p in nan_pos:
                    q0 = int(qrs[p]) - 1
                    q1 = int(qrs[p + 1]) - 1
                    seg = read_ecg_slice(ecg_ds, max(0, q0 - 2500), min(n_ecg, q1 + 2500))
                    seg_inner = read_ecg_slice(ecg_ds, q0, q1)
                    nan_details.append({
                        "subj_hash": f"S{int(sid):02d}",
                        "beat_idx": int(p),
                        "n_nan_total": n_nan,
                        "qrs_start_sec": float(qrs[p] / FS),
                        "qrs_end_sec": float(qrs[p + 1] / FS),
                        "rr_sec": float(rr[p]),
                        "ecg_nan_frac_inside_beat": float(np.mean(~np.isfinite(seg_inner))) if len(seg_inner) > 0 else np.nan,
                        "ecg_nan_frac_10s_ctx": float(np.mean(~np.isfinite(seg))) if len(seg) > 0 else np.nan,
                        "prev_ann": float(ann[p - 1]) if p > 0 else np.nan,
                        "next_ann": float(ann[p + 1]) if p + 1 < len(ann) else np.nan,
                    })

            # Extract non-overlapping 60-beat clean homogeneous windows
            w_size = 60
            n_w = len(ann) // w_size
            c0_list, c1_list = [], []
            for k in range(n_w):
                s_i, e_i = k * w_size, (k + 1) * w_size
                a_w = ann[s_i:e_i]
                if not np.all(np.isfinite(a_w)):
                    continue
                u_vals = np.unique(a_w)
                if len(u_vals) != 1 or u_vals[0] not in (0.0, 1.0):
                    continue
                rr_w = rr[s_i:e_i]
                if not np.all(np.isfinite(rr_w)):
                    continue
                if np.min(rr_w) < 0.25 or np.max(rr_w) > 2.5:
                    continue
                if np.max(diff_rr[s_i:e_i]) >= 0.05:
                    continue
                mets = extract_window_metrics(rr_w)
                lbl = int(u_vals[0])
                win_rows.append({"sid": sid, "label": lbl, "start_beat": s_i, **mets})
                if lbl == 0:
                    c0_list.append(s_i)
                else:
                    c1_list.append(s_i)

            # Find 0->1 and 1->0 transitions surrounded by >=12 consistent beats and finite ECG
            onsets = np.where((ann[:-1] == 0.0) & (ann[1:] == 1.0))[0]
            offsets = np.where((ann[:-1] == 1.0) & (ann[1:] == 0.0))[0]
            clean_on, clean_off = [], []
            for idx_t in onsets:
                if idx_t >= 12 and idx_t + 13 < len(ann):
                    if np.all(ann[idx_t - 10:idx_t + 1] == 0.0) and np.all(ann[idx_t + 1:idx_t + 12] == 1.0):
                        if np.all(rr[idx_t - 10:idx_t + 12] < 2.5):
                            clean_on.append(int(idx_t))
            for idx_t in offsets:
                if idx_t >= 12 and idx_t + 13 < len(ann):
                    if np.all(ann[idx_t - 10:idx_t + 1] == 1.0) and np.all(ann[idx_t + 1:idx_t + 12] == 0.0):
                        if np.all(rr[idx_t - 10:idx_t + 12] < 2.5):
                            clean_off.append(int(idx_t))

            strip_candidates[sid] = {
                "fpath": fpath,
                "c0": c0_list,
                "c1": c1_list,
                "onsets": clean_on,
                "offsets": clean_off,
                "n_ecg": n_ecg,
            }

            pt_rows.append({
                "subject_id": sid,
                "n_ecg_samples": n_ecg,
                "nominal_hours": n_ecg / FS / 3600.0,
                "n_qrs": len(qrs),
                "n_ann": len(ann),
                "n_code_0": n_0,
                "n_code_1": n_1,
                "n_code_nan": n_nan,
                "n_code_other": n_other,
                "frac_code_1": n_1 / max(1, n_0 + n_1),
                "dqrs_rr_abs_diff_median_s": float(np.median(diff_rr[np.isfinite(diff_rr)])),
                "dqrs_rr_abs_diff_p99_s": float(np.percentile(diff_rr[np.isfinite(diff_rr)], 99)),
                "dqrs_rr_abs_diff_max_s": float(np.nanmax(diff_rr)),
                "n_clean_60b_win_0": len(c0_list),
                "n_clean_60b_win_1": len(c1_list),
            })

    pt_df = pd.DataFrame(pt_rows)
    win_df = pd.DataFrame(win_rows)

    # Pooled & within-patient physiological separation
    pooled_auc_rmssd = float(roc_auc_score(win_df["label"], win_df["rr_rmssd_ms"]))
    pooled_auc_cv = float(roc_auc_score(win_df["label"], win_df["rr_cv"]))
    pooled_auc_iqr = float(roc_auc_score(win_df["label"], win_df["drr_iqr_over_med"]))

    dual_pts = []
    for sid, grp in win_df.groupby("sid"):
        g0 = grp[grp["label"] == 0]
        g1 = grp[grp["label"] == 1]
        if len(g0) >= 5 and len(g1) >= 5:
            pt_auc_rmssd = float(roc_auc_score(grp["label"], grp["rr_rmssd_ms"]))
            pt_auc_iqr = float(roc_auc_score(grp["label"], grp["drr_iqr_over_med"]))
            dual_pts.append({
                "subject_id": sid,
                "n_win_0": len(g0),
                "n_win_1": len(g1),
                "med_rmssd_0_ms": float(g0["rr_rmssd_ms"].median()),
                "med_rmssd_1_ms": float(g1["rr_rmssd_ms"].median()),
                "med_iqr_0": float(g0["drr_iqr_over_med"].median()),
                "med_iqr_1": float(g1["drr_iqr_over_med"].median()),
                "pt_auroc_rmssd": pt_auc_rmssd,
                "pt_auroc_iqr": pt_auc_iqr,
                "rmssd_1_gt_0": bool(g1["rr_rmssd_ms"].median() > g0["rr_rmssd_ms"].median()),
                "iqr_1_gt_0": bool(g1["drr_iqr_over_med"].median() > g0["drr_iqr_over_med"].median()),
            })
    dual_df = pd.DataFrame(dual_pts)

    pt_merged = pt_df.merge(dual_df, on="subject_id", how="left")
    pt_merged.to_csv(LOCAL_OUT / "per_patient_code_verification.csv", index=False)
    if nan_details:
        pd.DataFrame(nan_details).to_csv(LOCAL_OUT / "nan_annotation_diagnostics.csv", index=False)

    w0 = win_df[win_df["label"] == 0]
    w1 = win_df[win_df["label"] == 1]

    summary_rows = [
        {"metric": "n_files_checked", "value": float(len(pt_df)), "detail": "All 39 ECG MAT-files verified len(AF_annotation)==len(rr)==len(QRSindex)-1"},
        {"metric": "n_files_other_codes", "value": float((pt_df["n_code_other"] > 0).sum()), "detail": "Files containing codes outside {0, 1, NaN}"},
        {"metric": "n_files_with_nan_ann", "value": float((pt_df["n_code_nan"] > 0).sum()), "detail": f"Total NaN beats={int(pt_df['n_code_nan'].sum())}"},
        {"metric": "max_dqrs_rr_median_diff_s", "value": float(pt_df["dqrs_rr_abs_diff_median_s"].max()), "detail": "Max across 39 files of median(|diff(QRS)/500 - rr|)"},
        {"metric": "n_clean_60b_win_code0", "value": float(len(w0)), "detail": f"Median RMSSD={w0['rr_rmssd_ms'].median():.2f} ms (IQR {w0['rr_rmssd_ms'].quantile(0.25):.2f}-{w0['rr_rmssd_ms'].quantile(0.75):.2f})"},
        {"metric": "n_clean_60b_win_code1", "value": float(len(w1)), "detail": f"Median RMSSD={w1['rr_rmssd_ms'].median():.2f} ms (IQR {w1['rr_rmssd_ms'].quantile(0.25):.2f}-{w1['rr_rmssd_ms'].quantile(0.75):.2f})"},
        {"metric": "code0_med_drr_iqr_over_med", "value": float(w0["drr_iqr_over_med"].median()), "detail": f"IQR {w0['drr_iqr_over_med'].quantile(0.25):.4f}-{w0['drr_iqr_over_med'].quantile(0.75):.4f}"},
        {"metric": "code1_med_drr_iqr_over_med", "value": float(w1["drr_iqr_over_med"].median()), "detail": f"IQR {w1['drr_iqr_over_med'].quantile(0.25):.4f}-{w1['drr_iqr_over_med'].quantile(0.75):.4f}"},
        {"metric": "pooled_win_auroc_rr_rmssd", "value": pooled_auc_rmssd, "detail": "Direction: higher RMSSD -> label==1 (AF)"},
        {"metric": "pooled_win_auroc_rr_cv", "value": pooled_auc_cv, "detail": "Direction: higher CV -> label==1 (AF)"},
        {"metric": "pooled_win_auroc_drr_iqr_over_med", "value": pooled_auc_iqr, "detail": "Direction: higher dRR IQR/med -> label==1 (AF)"},
        {"metric": "n_dual_rhythm_patients_ge5_win_each", "value": float(len(dual_df)), "detail": "Patients with >=5 clean 60-beat windows in both 0 and 1"},
        {"metric": "frac_dual_patients_rmssd_1_gt_0", "value": float(dual_df["rmssd_1_gt_0"].mean()) if len(dual_df) else np.nan, "detail": f"{int(dual_df['rmssd_1_gt_0'].sum())}/{len(dual_df)} dual-rhythm patients have median RMSSD(1) > RMSSD(0)"},
        {"metric": "frac_dual_patients_iqr_1_gt_0", "value": float(dual_df["iqr_1_gt_0"].mean()) if len(dual_df) else np.nan, "detail": f"{int(dual_df['iqr_1_gt_0'].sum())}/{len(dual_df)} dual-rhythm patients have median dRR_IQR(1) > dRR_IQR(0)"},
        {"metric": "median_within_patient_auroc_rmssd", "value": float(dual_df["pt_auroc_rmssd"].median()) if len(dual_df) else np.nan, "detail": f"IQR {dual_df['pt_auroc_rmssd'].quantile(0.25):.4f}-{dual_df['pt_auroc_rmssd'].quantile(0.75):.4f}"},
    ]
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RES / "physiological_code_verification_summary.csv", index=False)

    # Figure 2: RR Irregularity Separation (0 vs 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    r0 = np.clip(w0["rr_rmssd_ms"].values, 1.0, 500.0)
    r1 = np.clip(w1["rr_rmssd_ms"].values, 1.0, 500.0)
    bp = ax1.boxplot([r0, r1], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
    bp["boxes"][0].set_facecolor("#4393C3"); bp["boxes"][0].set_alpha(0.75)
    bp["boxes"][1].set_facecolor("#D6604D"); bp["boxes"][1].set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#111111"); med.set_linewidth(1.8)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Code 0 (n={len(r0):,})", f"Code 1 (n={len(r1):,})"])
    ax1.set_ylabel("60-Beat RR RMSSD (ms)")
    ax1.set_title(f"A. Window RR Irregularity (Pooled AUROC = {pooled_auc_rmssd:.3f})", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    for _, row in dual_df.iterrows():
        col = "#D6604D" if row["rmssd_1_gt_0"] else "#7B818A"
        ax2.plot([0, 1], [row["med_rmssd_0_ms"], row["med_rmssd_1_ms"]], marker="o", ms=4.5, lw=1.2, color=col, alpha=0.8)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Code 0 (within-patient)", "Code 1 (within-patient)"])
    ax2.set_ylabel("Within-Patient Median RR RMSSD (ms)")
    ax2.set_title(f"B. Paired Dual-Rhythm Patients ({int(dual_df['rmssd_1_gt_0'].sum())}/{len(dual_df)} Code 1 > Code 0)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "Fig2_RR_Irregularity_0_vs_1_Separation.png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / "Fig2_RR_Irregularity_0_vs_1_Separation.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Figure 1: 500-Hz ECG Strips for Code 0, Code 1, Onset (0->1), Offset (1->0)
    # Pick 4 dual-rhythm subjects with clean transitions and finite ECG (anonymized as Subject A-D)
    cand_sids = [sid for sid, d in strip_candidates.items() if len(d["c0"]) >= 5 and len(d["c1"]) >= 5 and (len(d["onsets"]) > 0 or len(d["offsets"]) > 0)]
    chosen_sids = cand_sids[:4]
    fig = plt.figure(figsize=(12.0, 9.2))
    gs = GridSpec(4, 2, hspace=0.52, wspace=0.18, left=0.06, right=0.98, top=0.92, bottom=0.06)

    # Top 2 rows: Clean 10s Code 0 vs Code 1 from Subject A and Subject B; Row 3: 0->1 Onset; Row 4: 1->0 Offset + NaN check
    for r_idx, sid in enumerate(chosen_sids[:2]):
        lbl_anon = ["Subject A", "Subject B"][r_idx]
        d = strip_candidates[sid]
        with h5py.File(d["fpath"], "r") as f:
            qrs = read_1d_h5(f["QRSindex"])
            rr = read_1d_h5(f["rr"])
            ecg_ds = f["ECG"]
            for c_idx, (b_list, code_lbl, col_line) in enumerate([(d["c0"], "Code 0 (Putative Non-AF)", "#2166AC"), (d["c1"], "Code 1 (Putative AF)", "#B2182B")]):
                ax = fig.add_subplot(gs[r_idx, c_idx])
                b0 = b_list[len(b_list) // 2]
                i0 = int(qrs[b0]) - 1
                i1 = min(d["n_ecg"], i0 + int(10 * FS))
                sig = clean_bandpass(read_ecg_slice(ecg_ds, i0, i1))
                t_rel = np.arange(len(sig)) / FS
                ax.plot(t_rel, sig, lw=0.75, color=col_line)
                q_in = qrs[(qrs >= i0 + 1) & (qrs < i1 + 1)] - (i0 + 1)
                q_t = q_in / FS
                if len(q_t) > 1:
                    rr_seg = np.diff(q_t) * 1000.0
                    rmssd_s = float(np.sqrt(np.mean(np.diff(rr_seg) ** 2))) if len(rr_seg) > 2 else np.nan
                    ax.scatter(q_t, sig[np.clip(q_in.astype(int), 0, len(sig) - 1)], s=12, color="black", zorder=4)
                    ttl_stat = f"RMSSD={rmssd_s:.0f} ms | RR=[{rr_seg.min():.0f}-{rr_seg.max():.0f}] ms"
                else:
                    ttl_stat = ""
                ax.set_xlim(0, 10)
                ax.set_title(f"{lbl_anon} — {code_lbl} ({ttl_stat})", fontsize=8.3, fontweight="bold")
                ax.set_ylabel("uV (BP)")
                ax.set_xlabel("Time (s)")

    # Row 2 & 3: Transitions (left) & NaN/extra transition (right)
    trans_slots = []
    for sid in chosen_sids:
        if strip_candidates[sid]["onsets"]:
            trans_slots.append((sid, strip_candidates[sid]["onsets"][0], "0 -> 1 Onset Transition"))
            break
    for sid in chosen_sids:
        if strip_candidates[sid]["offsets"]:
            trans_slots.append((sid, strip_candidates[sid]["offsets"][0], "1 -> 0 Termination Transition"))
            break
    # Two extra transitions from remaining subjects
    for sid in cand_sids:
        if len(trans_slots) >= 4:
            break
        if strip_candidates[sid]["offsets"] and all(x[0] != sid or x[2] != "1 -> 0 Termination Transition" for x in trans_slots):
            trans_slots.append((sid, strip_candidates[sid]["offsets"][0], "1 -> 0 Termination Transition"))
        elif strip_candidates[sid]["onsets"] and all(x[0] != sid or x[2] != "0 -> 1 Onset Transition" for x in trans_slots):
            trans_slots.append((sid, strip_candidates[sid]["onsets"][0], "0 -> 1 Onset Transition"))

    for idx_slot, (sid, b_tr, t_title) in enumerate(trans_slots[:4]):
        rr_pos = 2 + (idx_slot // 2)
        cc_pos = idx_slot % 2
        ax = fig.add_subplot(gs[rr_pos, cc_pos])
        d = strip_candidates[sid]
        with h5py.File(d["fpath"], "r") as f:
            qrs = read_1d_h5(f["QRSindex"])
            ann = read_1d_h5(f["AF_annotation"])
            ecg_ds = f["ECG"]
            t_center = qrs[b_tr + 1] / FS
            i0 = max(0, int((t_center - 7.5) * FS))
            i1 = min(d["n_ecg"], int((t_center + 7.5) * FS))
            sig = clean_bandpass(read_ecg_slice(ecg_ds, i0, i1))
            t_rel = np.arange(len(sig)) / FS - (t_center - i0 / FS)
            ax.plot(t_rel, sig, lw=0.7, color="#222222")
            # Shade beat-to-beat intervals [qrs[k], qrs[k+1]] by code
            lo_b = max(0, b_tr - 14)
            hi_b = min(len(ann), b_tr + 15)
            for bk in range(lo_b, hi_b):
                ts = qrs[bk] / FS - t_center
                te = qrs[bk + 1] / FS - t_center
                col_sh = "#D6604D" if ann[bk] == 1.0 else "#4393C3"
                ax.axvspan(ts, te, color=col_sh, alpha=0.18, lw=0)
            ax.axvline(0.0, ls="--", color="black", lw=1.0)
            ax.set_xlim(-7.5, 7.5)
            ax.set_title(f"Subject C/D — {t_title} (Blue=Code 0, Red=Code 1)", fontsize=8.3, fontweight="bold")
            ax.set_ylabel("uV (BP)")
            ax.set_xlabel("Seconds relative to transition QRS")

    fig.suptitle("Zenodo v6 (500 Hz ECG) Visual Verification: Code 0 vs Code 1 & Beat-Interval Transitions", fontsize=10.5, fontweight="bold")
    fig.savefig(FIG / "Fig1_ECG_Strips_0_vs_1_Verification.png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / "Fig1_ECG_Strips_0_vs_1_Verification.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print("=== PHYSIOLOGICAL CODE VERIFICATION SUMMARY ===")
    print(sum_df.to_string(index=False))
    if nan_details:
        print("\n=== NaN ANNOTATION DIAGNOSTICS ===")
        print(pd.DataFrame(nan_details).to_string(index=False))


if __name__ == "__main__":
    main()
