"""Priority 6: Pilot-50 targeted ECG adjudication packet (concordant & discordant transitions) + agreement summary."""
import os
import numpy as np
import pandas as pd
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
TAB = f"{BASE}/tables"
FIG = f"{BASE}/figures"
FOR = f"{BASE}/forensic"

adf = pd.read_csv(f"{TAB}/pilot50_detector_agreement.csv")
print("=== PILOT-50 ARNET2 vs ARNETECG AGREEMENT ===")
print(adf[["common_usable_h", "agreement_frac"]].describe().to_string())

ep = pd.read_csv(f"{TAB}/pilot50_episodes.csv")
a2 = ep[(ep["estimator"] == "ArNet2_decoded") & ep["has_off"]].copy()
ae = ep[(ep["estimator"] == "ArNetECG_decoded") & ep["has_off"]].copy()

# Find concordant offsets (ArNet2 and ArNetECG offset within 60s) and discordant offsets (ArNet2 offset with no ArNetECG offset within 120s)
samples = []
for r in a2.itertuples(index=False):
    sub_ae = ae[ae["wf_filename"] == r.wf_filename]
    d_min = np.min(np.abs(sub_ae["end_s"].to_numpy() - r.end_s)) if len(sub_ae) else 1e9
    samples.append({
        "subject_id": r.subject_id, "wf_filename": r.wf_filename, "t_offset_s": r.end_s,
        "dur_s": r.dur_s, "sustained_6m": r.sustained_6m, "dist_to_arnetecg_s": float(d_min),
        "concordance": "CONCORDANT_<=60s" if d_min <= 60.0 else "DISCORDANT_>120s" if d_min > 120.0 else "NEAR_60_120s"
    })
sdf = pd.DataFrame(samples)
# Sample up to 3 concordant sustained, 3 concordant short, 3 discordant sustained, 3 discordant short
pkt = []
for conc in ["CONCORDANT_<=60s", "DISCORDANT_>120s"]:
    for sust in [True, False]:
        sub = sdf[(sdf["concordance"] == conc) & (sdf["sustained_6m"] == sust)].drop_duplicates("subject_id").head(3)
        pkt.append(sub)
pkt_df = pd.concat(pkt, ignore_index=True)
pkt_df.to_csv(f"{TAB}/pilot50_adjudication_packet_manifest.csv", index=False)
print("\n=== PILOT-50 ADJUDICATION PACKET MANIFEST ===")
print(pkt_df.to_string(index=False))

# Plot 4 representative strips (2 concordant, 2 discordant) +/- 15s around offset
fig, axes = plt.subplots(min(4, len(pkt_df)), 1, figsize=(11, 7.5))
chosen = pd.concat([
    pkt_df[pkt_df["concordance"] == "CONCORDANT_<=60s"].head(2),
    pkt_df[pkt_df["concordance"] == "DISCORDANT_>120s"].head(2)
], ignore_index=True)
for ax, r in zip(np.atleast_1d(axes), chosen.itertuples(index=False)):
    pdir = f"p{int(r.subject_id):06d}"
    rec_path = f"{DATA_ROOT}/{pdir[:3]}/{pdir}/{r.wf_filename}"
    try:
        hdr = wfdb.rdheader(rec_path)
        fs = float(hdr.fs)
        s0 = max(0, int((r.t_offset_s - 15.0) * fs))
        s1 = min(int(hdr.sig_len), int((r.t_offset_s + 15.0) * fs))
        rec = wfdb.rdrecord(rec_path, sampfrom=s0, sampto=s1)
        ci = rec.sig_name.index("II") if "II" in (rec.sig_name or []) else 0
        t = (np.arange(len(rec.p_signal)) + s0) / fs - r.t_offset_s
        ax.plot(t, rec.p_signal[:, ci], lw=0.8, color="#111827")
        ax.axvline(0.0, color="#DC2626", ls="--", lw=1.1)
        ax.set_xlim(-15, 15)
        ax.set_ylabel("mV", fontsize=8)
        ax.set_title(f"Pt {int(r.subject_id):06d} | {r.concordance} | dur={r.dur_s/60:.1f} min | offset={r.t_offset_s:.1f}s", loc="left", fontsize=8.5, fontweight="bold")
    except Exception as e:
        ax.set_title(f"Error {r.wf_filename}: {e}", loc="left")
axes[-1].set_xlabel("Seconds relative to ArNet2 decoded AF offset", fontsize=8.5)
plt.tight_layout()
plt.savefig(f"{FIG}/fig4_pilot50_adjudication_strips.png", dpi=180)
plt.close()
print("Saved fig4_pilot50_adjudication_strips.png")
