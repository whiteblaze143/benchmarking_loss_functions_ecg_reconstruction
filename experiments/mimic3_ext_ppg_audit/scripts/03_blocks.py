"""Tasks 3-4: timestamp continuity audit and contiguous-block quantification.
Segment end = start_segment + 30 s (30 s = 3750 samples / 125 Hz; verified on local headers only).
Contiguity tolerance = 1 s (timestamp resolution of start_segment is 1 s).
Blocks never span record_id boundaries (conservative; cross-record adjacency counted separately)."""
import json, glob, os
import pandas as pd, numpy as np
BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit"
ROOT = "/data/mithunmanivannan/datasets/mimic3_ext_ppg"
T = f"{BASE}/tables"; W = f"{BASE}/work"
SEG, TOL = 30, 1
df = pd.read_parquet(f"{W}/metadata_slim.parquet", columns=["record_id","signal_file_name","patient","folder_path","start_segment","event_rhythm",
      "vector_10s_ecg_sqi","vector_10s_ecg_sqi_has","vector_10s_pleth_sqi_has","vector_10s_abp_sqi_has","resp_has","icustay_id","event_id","segment_id"])
df["t0"] = pd.to_datetime(df["start_segment"]).astype("int64") // 10**9
df["t1"] = df["t0"] + SEG
q = df["vector_10s_ecg_sqi"].str.extract(r"\[(-?\d+|nan), (-?\d+|nan), (-?\d+|nan)\]")
df["ecg_all1"] = (q == "1").all(axis=1)
df["ecg_any_sqi"] = df["vector_10s_ecg_sqi_has"]
for c in ["patient","record_id","icustay_id","event_rhythm"]: df[c] = df[c].astype("category")
df = df.drop(columns=["vector_10s_ecg_sqi","start_segment"])
out = {}
# duplicates / overlaps over ALL segments (before ECG filtering)
dup = df.duplicated(["record_id","t0"], keep=False); out["segments_sharing_record_and_start"] = int(dup.sum())
d2 = df.drop_duplicates(["record_id","t0"], keep="first").copy()
out["segments_after_dedupe"] = len(d2)
lab_conf = df[dup].groupby(["record_id","t0"], observed=True)["event_rhythm"].nunique()
out["duplicate_start_groups"] = int(len(lab_conf)); out["duplicate_start_groups_with_conflicting_rhythm"] = int((lab_conf > 1).sum())
# sort; gap to running max end within record
d2 = d2.sort_values(["patient","icustay_id","record_id","t0"], kind="mergesort").reset_index(drop=True)
g = d2.groupby(["record_id"], observed=True, sort=False)
d2["prev_maxend"] = g["t1"].transform(lambda s: s.cummax().shift())
d2["gap"] = d2["t0"] - d2["prev_maxend"]
first = d2["gap"].isna()
out["records"] = int(d2["record_id"].nunique())
gp = d2.loc[~first, "gap"]
out["adjacent_pairs_within_record"] = int(len(gp)); out["pairs_contiguous(|gap|<=1s)"] = int((gp.abs() <= TOL).sum())
out["pairs_overlap(gap<-1s)"] = int((gp < -TOL).sum()); out["pairs_gap(gap>1s)"] = int((gp > TOL).sum())
bins = [-10**9, -TOL-1, TOL, 30, 60, 300, 900, 3600, 6*3600, 24*3600, 10**12]
lab = ["overlap","contiguous","1-30s","30-60s","1-5min","5-15min","15-60min","1-6h","6-24h",">24h"]
gh = pd.cut(gp, bins=bins, labels=lab); out["gap_hist"] = gh.value_counts().reindex(lab).astype(int).to_dict()
pd.Series(out["gap_hist"]).to_csv(f"{T}/gap_distribution.csv", header=["pairs"])
# cross-record adjacency (same patient+icustay, consecutive records)
rec = d2.groupby(["patient","icustay_id","record_id"], observed=True).agg(t0=("t0","min"), t1=("t1","max")).reset_index().sort_values(["patient","icustay_id","t0"])
rec = rec[rec.groupby(["patient","icustay_id"], observed=True)["t0"].transform("size") > 0]
rec["prev_t1"] = rec.groupby(["patient","icustay_id"], observed=True)["t1"].shift()
cg = (rec["t0"] - rec["prev_t1"]).dropna()
out["cross_record_pairs"] = int(len(cg)); out["cross_record_pairs_contiguous"] = int((cg.abs() <= TOL).sum()); out["cross_record_pairs_overlapping"] = int((cg < -TOL).sum())

def blocks(d, tol_gap):
    d = d.sort_values(["patient","icustay_id","record_id","t0"], kind="mergesort").copy()
    gg = d.groupby("record_id", observed=True, sort=False)
    d["pm"] = gg["t1"].transform(lambda s: s.cummax().shift()); gap = d["t0"] - d["pm"]
    new = gap.isna() | (gap > tol_gap)
    d["bid"] = new.cumsum()
    return d

def summarize(d, tag):
    b = d.groupby("bid").agg(patient=("patient","first"), icu=("icustay_id","first"), record=("record_id","first"), t0=("t0","min"), t1=("t1","max"),
        n=("t0","size"), covered=("t0", lambda s: 0), af=("event_rhythm", lambda s: (s=="AF").sum()))
    return b
# ECG-available segments -> strict contiguous blocks
e = d2[d2["ecg_any_sqi"]].copy()
out["segments_with_ecg_sqi"] = len(e); out["segments_ecg_all_three_windows_sqi1"] = int(d2["ecg_all1"].sum())
def mk_blocks(e, tol_gap, tag):
    e = blocks(e, tol_gap)
    e["is_af"] = (e["event_rhythm"] == "AF")
    e["af_sec"] = np.where(e["is_af"], SEG, 0)
    grp = e.groupby("bid", sort=False)
    b = grp.agg(patient=("patient","first"), icustay_id=("icustay_id","first"), record_id=("record_id","first"), t0=("t0","min"), t1=("t1","max"),
        n_seg=("t0","size"), af_seg=("is_af","sum"), pleth=("vector_10s_pleth_sqi_has","mean"), abp=("vector_10s_abp_sqi_has","mean"),
        resp=("resp_has","mean"), ecg_hq=("ecg_all1","mean"))
    # AF/non-AF transitions in start order
    e["lab_af"] = e["is_af"].astype(int)
    e["chg"] = (e["lab_af"] != grp["lab_af"].shift()) & grp["lab_af"].shift().notna()
    b["af_transitions"] = e.groupby("bid")["chg"].sum()
    b["any_nonAF"] = grp["is_af"].apply(lambda s: (~s).any())
    # union covered seconds = n_seg*30 minus overlaps handled by dedupe on (record,t0); overlap residual possible
    e["ov"] = np.maximum(0, e["pm"].fillna(e["t0"]) - e["t0"]).clip(upper=SEG) if "pm" in e else 0
    b["covered_sec"] = b["n_seg"] * SEG - e.groupby("bid")["ov"].sum()
    b["span_sec"] = b["t1"] - b["t0"]; b["coverage"] = b["covered_sec"] / b["span_sec"]
    b["span_h"] = b["span_sec"] / 3600
    b["local_n_seg"] = e.groupby("bid")["local"].sum() if "local" in e else 0
    b.to_parquet(f"{W}/blocks_{tag}.parquet"); return b
loc_set = set(os.path.relpath(p, ROOT)[:-4] for p in glob.glob(f"{ROOT}/p0?/p*/*.hea"))
e["local"] = e["folder_path"].isin(loc_set)
B = mk_blocks(e, TOL, "strict")
out["strict_blocks_total"] = len(B)
THR = [("15min",0.25),("30min",0.5),("1h",1),("3h",3),("6h",6),("12h",12),("24h",24),("48h",48),("72h",72)]
rows = []
for name, h in THR:
    s = B[B["span_h"] >= h]
    pa = s.groupby("patient", observed=True).agg(af=("af_seg","sum"), nonaf=("any_nonAF","any"), tr=("af_transitions","sum"))
    rows.append(dict(threshold=name, patients=len(pa), blocks=len(s), monitored_hours=s["span_h"].sum(),
        patients_with_AF=int((pa["af"]>0).sum()), patients_AF_and_nonAF=int(((pa["af"]>0)&pa["nonaf"]).sum()),
        patients_multiple_AF_transitions=int((pa["tr"]>=2).sum()), mean_frac_ecg_all_windows_sqi1=float(s["ecg_hq"].mean()) if len(s) else np.nan,
        pleth_availability=float(s["pleth"].mean()) if len(s) else np.nan, abp_availability=float(s["abp"].mean()) if len(s) else np.nan,
        resp_availability=float(s["resp"].mean()) if len(s) else np.nan, blocks_with_local_waveforms=int((s["local_n_seg"]>0).sum())))
R = pd.DataFrame(rows); R.to_csv(f"{T}/strict_blocks_by_threshold.csv", index=False); print(R.to_string())
# coverage-threshold analysis: chain ECG-available segments with gap tolerance of 5 min, coverage = covered/span
C = mk_blocks(e, 300, "chain5min")
cr = []
for cov in [0.90, 0.95, 0.99, 1.00]:
    for name, h in THR:
        s = C[(C["span_h"] >= h) & (C["coverage"] >= cov - 1e-9)]
        pa = s.groupby("patient", observed=True).agg(af=("af_seg","sum"), nonaf=("any_nonAF","any"))
        cr.append(dict(min_coverage=cov, threshold=name, patients=len(pa), blocks=len(s), monitored_hours=s["span_h"].sum(),
            patients_with_AF=int((pa["af"]>0).sum()), patients_AF_and_nonAF=int(((pa["af"]>0)&pa["nonaf"]).sum())))
CR = pd.DataFrame(cr); CR.to_csv(f"{T}/chain5min_blocks_by_coverage.csv", index=False); print(CR.to_string())
# local-waveform-only blocks
el = e[e["local"]]; BL = mk_blocks(el, TOL, "local_strict")
out["local_strict_blocks"] = len(BL); out["local_max_block_span_h"] = float(BL["span_h"].max()); out["local_blocks_ge_15min"] = int((BL["span_h"] >= 0.25).sum())
out["local_blocks_ge_1h"] = int((BL["span_h"] >= 1).sum()); out["local_block_span_h_quantiles"] = BL["span_h"].quantile([.5,.9,.99]).to_dict()
out["strict_block_span_h_quantiles"] = B["span_h"].quantile([.5,.9,.99,.999]).to_dict(); out["strict_block_max_h"] = float(B["span_h"].max())
out["chain5_block_max_h"] = float(C["span_h"].max())
json.dump(out, open(f"{T}/continuity.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
