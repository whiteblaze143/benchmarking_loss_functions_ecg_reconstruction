import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
TAB = f"{BASE}/tables"
FIG = f"{BASE}/figures"
os.makedirs(FIG, exist_ok=True)

edf = pd.read_csv(f"{TAB}/bashar_45_detector_evaluation.csv")
tdf = pd.read_csv(f"{TAB}/bashar_45_timing_errors.csv")
ldf = pd.read_csv(f"{TAB}/bashar_45_record_timelines.csv")
rdf = pd.read_csv(f"{TAB}/bashar_45_records_reconciled.csv")

# 1. Timing error summary (median [IQR] absolute error in seconds)
tsum = tdf.groupby(["detector", "strategy", "boundary"])["abs_err_sec"].agg(
    n="count",
    median_s="median",
    q25_s=lambda s: np.percentile(s, 25),
    q75_s=lambda s: np.percentile(s, 75),
).reset_index()
tsum.to_csv(f"{TAB}/bashar_45_timing_errors_summary.csv", index=False)
print("=== TIMING ERRORS (non-boundary-censored) ===")
print(tsum[tsum["strategy"].isin(["raw", "bridge60s_min60s"])].to_string(index=False))

# 2. Signal quality / usable ECG coverage summary
u_sum = ldf[ldf["strategy"] == "raw"].groupby("detector").agg(
    records=("wf_filename", "count"),
    total_usable_h=("usable_h", "sum"),
    total_pred_af_h=("pred_af_h", "sum"),
).reset_index()
print("\n=== USABLE COVERAGE BY DETECTOR (out of 1938.34 h header / 1914.12 h union) ===")
print(u_sum.to_string(index=False))

# 3. Highlighted cases: p004490, p022954, p014079
cases = ldf[ldf["wf_filename"].str.startswith(("p004490-2151-01-07", "p022954", "p014079")) & (ldf["strategy"].isin(["raw", "bridge60s_min60s"]))]
print("\n=== HIGHLIGHTED CASES ===")
print(cases[["detector", "strategy", "wf_filename", "usable_h", "pred_af_h", "pred_burden", "n_pred_episodes", "longest_pred_h"]].to_string(index=False))

# Figure 1: Detector performance & false interruption comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
dets = ["ArNet2", "ArNetECG", "ECGFounder_ZNorm_10s", "RR_GBDT_AutoQRS"]
dlabels = ["ArNet2", "ArNetECG", "ECGFounder", "RR-GBDT"]
strats = ["raw", "min60s", "bridge30s", "bridge60s_min60s"]
slabels = ["Raw", "Min >=60s", "Bridge <=30s", "Bridge <=60s + Min >=60s"]
colors = ["#9CA3AF", "#60A5FA", "#F59E0B", "#1D4E89"]

x = np.arange(len(dets))
w = 0.19

for ax, col, title, ylab in [
    (axes[0, 0], "af_sens_pat_wt", "A  AF Sensitivity (patient-weighted)", "Sensitivity"),
    (axes[0, 1], "nonaf_spec_pat_wt", "B  Non-AF Specificity (patient-weighted)", "Specificity"),
    (axes[1, 0], "false_int_per_af_h", "C  False Interruptions per Annotated AF Hour", "False interruptions / AF h"),
    (axes[1, 1], "false_ep_per_nonaf_h", "D  False AF Episodes per Verified Non-AF Hour", "False episodes / non-AF h"),
]:
    for i, (st, sl, c) in enumerate(zip(strats, slabels, colors)):
        sub = edf[edf["strategy"] == st].set_index("detector").reindex(dets)
        ax.bar(x + (i - 1.5) * w, sub[col], width=w, label=sl, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(dlabels, fontsize=9)
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    if "Sensitivity" in title or "Specificity" in title:
        ax.set_ylim(0.65, 1.02)
    else:
        ax.set_yscale("log")
        ax.set_ylim(0.005, 60)
axes[0, 0].legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig(f"{FIG}/fig1_detector_validation_comparison.png", dpi=200)
plt.savefig(f"{FIG}/fig1_detector_validation_comparison.pdf")
plt.close()

# Figure 2: Case timelines for p004490, p022954, p014079
target_wfs = [
    ("p004490-2151-01-07-12-36", "Patient 004490 (AF onset 0 h, offset 8.91 h)"),
    ("p022954-2136-02-29-17-52", "Patient 022954 (AF annotated throughout)"),
    ("p014079-2182-09-24-13-41", "Patient 014079 (3.96 h AF within 212 h recording)"),
]
fig, axes = plt.subplots(3, 1, figsize=(11, 7.2))
for ax, (wf, title) in zip(axes, target_wfs):
    pq = pd.read_parquet(f"{BASE}/predictions/{wf}.parquet")
    r = rdf[rdf["wf_filename"] == wf].iloc[0]
    dur_h = r["header_duration_h"]
    y_labels = ["Annotated AF", "ArNet2 (raw)", "ArNet2 (decoded)", "ArNetECG (decoded)", "ECGFounder (raw)", "ECGFounder (decoded)"]
    # Plot annotated AF
    if pd.notna(r["onset_sec"]) and pd.notna(r["offset_sec"]):
        ax.barh(5, (r["offset_sec"] - r["onset_sec"]) / 3600.0, left=r["onset_sec"] / 3600.0, height=0.6, color="#111111")
    # Helper to plot intervals
    def plot_det(y_idx, det, decoded, col):
        sub = pq[(pq["detector"] == det) & pq["usable"] & (pq["pred"] == 1)]
        ivs = sorted((float(a), float(b)) for a, b in zip(sub["start_sec"], sub["end_sec"]))
        if decoded:
            merged = []
            for a, b in ivs:
                if merged and a <= merged[-1][1] + 60.0:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            ivs = [(a, b) for a, b in merged if (b - a) >= 60.0]
        bars = [(a / 3600.0, max((b - a) / 3600.0, dur_h * 0.002)) for a, b in ivs]
        if bars:
            ax.broken_barh(bars, (y_idx - 0.3, 0.6), facecolors=col, edgecolors="none")
    plot_det(4, "ArNet2", False, "#1D4E89")
    plot_det(3, "ArNet2", True, "#2563EB")
    plot_det(2, "ArNetECG", True, "#059669")
    plot_det(1, "ECGFounder_ZNorm_10s", False, "#DC2626")
    plot_det(0, "ECGFounder_ZNorm_10s", True, "#EA580C")
    ax.set_yticks([5, 4, 3, 2, 1, 0])
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlim(0, dur_h)
    ax.set_xlabel("Recording time (hours)", fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIG}/fig2_case_timelines_bashar.png", dpi=200)
plt.savefig(f"{FIG}/fig2_case_timelines_bashar.pdf")
plt.close()
print("Saved fig1 and fig2 successfully.")
