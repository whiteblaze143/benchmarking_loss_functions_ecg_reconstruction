"""Task 5: exploratory chart-label AF burden / Charitos density in strictly contiguous ECG-available blocks."""
import sys, json
import pandas as pd, numpy as np
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density
BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit"
T = f"{BASE}/tables"; SEG = 30; TOL = 1
d = pd.read_parquet(f"{BASE}/work/metadata_slim.parquet", columns=["record_id","patient","start_segment","event_rhythm","event_id","vector_10s_ecg_sqi_has"])
d = d[d["vector_10s_ecg_sqi_has"]].copy()
d["t0"] = pd.to_datetime(d["start_segment"]).astype("int64") // 10**9
d = d.sort_values(["record_id","t0"], kind="mergesort").reset_index(drop=True)
same = d["record_id"].eq(d["record_id"].shift())
gap = d["t0"] - (d["t0"].shift() + SEG)
d["bid"] = (~same | (gap > TOL)).cumsum()
d["af"] = (d["event_rhythm"] == "AF").astype(np.int8)
d["ev"] = d["event_id"].astype(int)
grp = d.groupby("bid", sort=False)
b = grp.agg(patient=("patient","first"), record=("record_id","first"), t0=("t0","min"), n=("t0","size"), n_events=("ev","nunique"), n_labels=("event_rhythm","nunique"), afsum=("af","sum"))
b["span_h"] = b["n"] * SEG / 3600
d["prev_af"] = grp["af"].shift(); d["trans"] = d["prev_af"].notna() & (d["af"] != d["prev_af"])
b["transitions"] = d.groupby("bid")["trans"].sum()
out = {}
for name, h in [("15min", .25), ("30min", .5), ("1h", 1)]:
    s = b[b["span_h"] >= h - 1e-9]
    o = dict(blocks=len(s), patients=int(s["patient"].nunique()), blocks_single_event=int((s["n_events"] == 1).sum()),
             blocks_single_rhythm_label=int((s["n_labels"] == 1).sum()), blocks_all_AF=int((s["afsum"] == s["n"]).sum()),
             blocks_no_AF=int((s["afsum"] == 0).sum()), blocks_mixed=int(((s["afsum"] > 0) & (s["afsum"] < s["n"])).sum()))
    dens = []; epi = []; longest = []; bur = []; ons_off = []; pats_multi = set(); pats_off = set(); pats_term = set()
    for bid in s.index[(s["afsum"] > 0) & (s["afsum"] < s["n"])]:
        g = d[d["bid"] == bid]; a = g["af"].to_numpy(); n = len(a)
        edges = np.flatnonzero(np.diff(np.r_[0, a, 0]))
        iv = [(float(st * SEG), float(en * SEG)) for st, en in zip(edges[::2], edges[1::2])]
        D = charitos_density(iv, n * SEG); dens.append(D); epi.append(len(iv)); longest.append(max(e - s_ for s_, e in iv) / 3600)
        bur.append(a.mean()); pt = s.loc[bid, "patient"]
        if len(iv) >= 2: pats_multi.add(pt)
        offsets = [i for i, (st, en) in enumerate(iv) if en < n * SEG]; onsets = [i for i, (st, en) in enumerate(iv) if st > 0]
        o_off = len(offsets); ons_off.append(o_off)
        if o_off: pats_off.add(pt)
        if any((st > 0 and en < n * SEG) for st, en in iv): pats_term.add(pt)   # onset and offset both observed
    dd = np.array([x for x in dens if x is not None], float)
    o.update(mixed_blocks_with_defined_density=len(dd), density_ge_0_99=int((dd >= 0.99).sum()), density_median=float(np.median(dd)) if len(dd) else None,
             mixed_blocks_multi_episode=int(sum(e >= 2 for e in epi)), patients_multi_episode=len(pats_multi), candidate_AF_offsets=int(sum(ons_off)),
             patients_with_AF_offset=len(pats_off), patients_with_onset_and_offset_both_observed=len(pats_term),
             longest_run_h_max=float(max(longest)) if longest else None, burden_median_mixed=float(np.median(bur)) if bur else None)
    out[name] = o
b.to_parquet(f"{BASE}/work/blocks_label_summary.parquet")
json.dump(out, open(f"{T}/density_feasibility.json", "w"), indent=1); print(json.dumps(out, indent=1))
