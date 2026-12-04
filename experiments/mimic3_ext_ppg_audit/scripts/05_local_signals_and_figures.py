"""Local waveform sanity (readable .dat, NaN/flat ECG/PPG/ABP) + continuity figures."""
import glob, os, json
import numpy as np, pandas as pd, wfdb, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit"
ROOT = "/data/mithunmanivannan/datasets/mimic3_ext_ppg"; T = f"{BASE}/tables"; F = f"{BASE}/figures"
rows = []; fail = []
for h in sorted(glob.glob(f"{ROOT}/p0?/p*/*.hea")):
    p = h[:-4]
    if not os.path.exists(p + ".dat"): fail.append(os.path.relpath(p, ROOT) + " (no .dat)"); continue
    try: r = wfdb.rdrecord(p)
    except Exception as e: fail.append(f"{os.path.relpath(p, ROOT)} ({type(e).__name__})"); continue
    row = dict(folder_path=os.path.relpath(p, ROOT))
    for ch in ["II", "PLETH", "ABP", "RESP"]:
        if ch in r.sig_name:
            x = r.p_signal[:, r.sig_name.index(ch)]; row[f"{ch}_nan_frac"] = float(np.isnan(x).mean())
            xv = x[~np.isnan(x)]; row[f"{ch}_flat"] = bool(len(xv) == 0 or np.ptp(xv) == 0)
    rows.append(row)
S = pd.DataFrame(rows); S.to_csv(f"{T}/local_signal_check.csv", index=False)
res = dict(readable=len(S), unreadable=fail)
for ch in ["II", "PLETH", "ABP", "RESP"]:
    if f"{ch}_flat" in S: res[ch] = dict(n=int(S[f"{ch}_flat"].notna().sum()), flat=int(S[f"{ch}_flat"].sum()), any_nan=int((S[f"{ch}_nan_frac"] > 0).sum()), median_nan_frac=float(S[f"{ch}_nan_frac"].median()))
json.dump(res, open(f"{T}/local_signal_check.json", "w"), indent=1); print(json.dumps(res, indent=1))
# figures
g = pd.read_csv(f"{T}/gap_distribution.csv", index_col=0)["pairs"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
g.plot.bar(ax=ax[0], color="#374151"); ax[0].set_yscale("log"); ax[0].set_ylabel("Adjacent segment pairs"); ax[0].set_xlabel("Gap to preceding segment"); ax[0].set_title("A  Gap between consecutive segments (within record)", loc="left", fontsize=9)
B = pd.read_parquet(f"{BASE}/work/blocks_strict.parquet"); C = pd.read_parquet(f"{BASE}/work/blocks_chain5min.parquet")
for D, lab, c in [(B, "Contiguous (gap ≤ 1 s)", "#1D4E89"), (C, "Chained (gap ≤ 5 min)", "#C84B31")]:
    x = np.sort(D["span_h"].to_numpy()); ax[1].step(x, 1 - np.arange(len(x)) / len(x), where="post", label=lab, color=c)
ax[1].set_yscale("log"); ax[1].set_xscale("log"); ax[1].set_xlabel("Block duration (h)"); ax[1].set_ylabel("Fraction of blocks ≥ duration"); ax[1].legend(fontsize=7); ax[1].set_title("B  Observation-block durations", loc="left", fontsize=9)
for a, v in [(ax[1], 0.25)]: a.axvline(v, color="#9CA3AF", ls=":")
R = pd.read_csv(f"{T}/strict_blocks_by_threshold.csv"); ax[2].bar(R["threshold"], R["patients"], color="#1D4E89"); ax[2].set_yscale("log"); ax[2].set_ylabel("Patients with ≥1 contiguous block"); ax[2].set_xlabel("Minimum contiguous duration"); ax[2].set_title("C  Patients by contiguous duration", loc="left", fontsize=9)
for i, v in enumerate(R["patients"]): ax[2].text(i, max(v, 1) * 1.1, str(v), ha="center", fontsize=7)
plt.tight_layout(); plt.savefig(f"{F}/continuity_summary.png", dpi=200); plt.savefig(f"{F}/continuity_summary.pdf")
# representative timestamp plot: 4 longest strict blocks' records
d = pd.read_parquet(f"{BASE}/work/metadata_slim.parquet", columns=["record_id","start_segment","event_rhythm","event_id","vector_10s_ecg_sqi_has"])
top = B.sort_values("span_h", ascending=False)["record_id"].astype(str).unique()[:3]
fig, ax = plt.subplots(len(top), 1, figsize=(10, 2.2 * len(top)))
for a, rid in zip(np.atleast_1d(ax), top):
    s = d[d["record_id"] == rid].copy(); s["t"] = pd.to_datetime(s["start_segment"]); t0 = s["t"].min()
    s["x"] = (s["t"] - t0).dt.total_seconds() / 3600
    for lab, col in [("AF", "#C84B31")]: pass
    colors = np.where(s["event_rhythm"] == "AF", "#C84B31", "#1D4E89"); colors = np.where(s["vector_10s_ecg_sqi_has"], colors, "#9CA3AF")
    a.bar(s["x"], 1, width=30 / 3600, color=colors, align="edge"); a.set_yticks([]); a.set_ylabel("Record\n(anonymised)", fontsize=7); a.set_xlabel("Hours since first segment in record")
    a.set_title(f"Segments observed; blue = non-AF chart label, red = AF, grey = no ECG SQI (n={len(s)})", loc="left", fontsize=8)
plt.tight_layout(); plt.savefig(f"{F}/representative_timelines.png", dpi=200)
