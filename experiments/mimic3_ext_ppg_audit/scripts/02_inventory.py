"""Tasks 1-2: dataset inventory, local completeness, header + checksum verification, rhythm inventory."""
import os, hashlib, json, glob
import pandas as pd, numpy as np, wfdb
BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit"
ROOT = "/data/mithunmanivannan/datasets/mimic3_ext_ppg"
T = f"{BASE}/tables"
df = pd.read_parquet(f"{BASE}/work/metadata_slim.parquet")
out = {}
out["rows_metadata"] = len(df)
for c in ["patient","subject_id","icustay_id","record_id","event_id","segment_id"]:
    out[f"unique_{c}"] = int(df[c].nunique())
out["unique_signal_file_name"] = int(df["signal_file_name"].nunique())

# local files
hea = sorted(glob.glob(f"{ROOT}/p0?/p*/*.hea")); dat = sorted(glob.glob(f"{ROOT}/p0?/p*/*.dat"))
out["local_hea"], out["local_dat"] = len(hea), len(dat)
hs = {os.path.relpath(p, ROOT)[:-4] for p in hea}; ds = {os.path.relpath(p, ROOT)[:-4] for p in dat}
out["hea_without_dat"] = sorted(hs - ds); out["dat_without_hea"] = sorted(ds - hs)
out["local_patient_dirs"] = len({p.split("/")[1] for p in hs})
df["local"] = df["folder_path"].isin(hs)
out["metadata_rows_with_local_hea"] = int(df["local"].sum())
out["local_hea_not_in_metadata"] = len(hs - set(df["folder_path"]))
loc = df[df["local"]]
out["local_unique_patients"] = int(loc["patient"].nunique()); out["local_unique_icustays"] = int(loc["icustay_id"].nunique())
out["local_unique_records"] = int(loc["record_id"].nunique())
out["local_patients_with_all_their_metadata_segments_present"] = int((df.groupby("patient")["local"].all()).sum())
out["metadata_patients_with_any_local_file"] = int(df.groupby("patient")["local"].any().sum())
frac = df.groupby("patient")["local"].mean(); out["local_patient_completeness_median_fraction_of_segments"] = float(frac[frac > 0].median())

# checksums
sums = {}
with open(f"{ROOT}/SHA256SUMS.txt") as f:
    for line in f:
        parts = line.strip().split(None, 1)
        if len(parts) < 2: continue
        h, p = parts; sums[p.strip().lstrip("*")] = h
out["sha_entries"] = len(sums)
local_files = [os.path.relpath(p, ROOT) for p in hea + dat]
out["local_files_in_sha_list"] = sum(p in sums for p in local_files)
out["local_files_not_in_sha_list"] = sum(p not in sums for p in local_files)
out["sha_entries_without_local_file"] = sum((p not in set(local_files)) and p.endswith((".hea", ".dat")) for p in sums)
bad = 0; chk = 0; missing = 0
for p in local_files:
    if p not in sums: continue
    h = hashlib.sha256(open(f"{ROOT}/{p}", "rb").read()).hexdigest(); chk += 1
    bad += h != sums[p]
out["sha_checked_local_files"] = chk; out["sha_mismatch"] = bad
for p in ["metadata.csv", "README.md", "LICENSE.txt"]:
    if p in sums:
        hh = hashlib.sha256(); 
        with open(f"{ROOT}/{p}", "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): hh.update(b)
        out[f"sha_ok_{p}"] = hh.hexdigest() == sums[p]

# headers
rows = []
for p in sorted(hs):
    h = wfdb.rdheader(f"{ROOT}/{p}")
    rows.append(dict(folder_path=p, fs=h.fs, sig_len=h.sig_len, sig_name="|".join(h.sig_name), n_sig=h.n_sig))
H = pd.DataFrame(rows); H.to_csv(f"{T}/local_header_inventory.csv", index=False)
out["header_fs_counts"] = H["fs"].value_counts().to_dict(); out["header_sig_len_counts"] = H["sig_len"].value_counts().head(5).to_dict()
for ch in ["PLETH", "II", "ABP", "RESP"]:
    out[f"local_segments_with_{ch}_in_header"] = int(H["sig_name"].str.split("|").apply(lambda s: ch in s).sum())
out["header_sig_name_combos"] = H["sig_name"].value_counts().head(10).to_dict()

# metadata SQI flags (full)
for c in ["vector_10s_ecg_sqi", "vector_10s_pleth_sqi", "vector_10s_abp_sqi", "resp"]:
    col = c + "_has" if c != "resp" else "resp_has"
    out[f"full_segments_{c}_nonmissing"] = int(df[col].sum()); out[f"local_segments_{c}_nonmissing"] = int(loc[col].sum())

# rhythm inventory (full and local)
def rhythm_tab(d, name):
    g = d.groupby("event_rhythm")
    t = pd.DataFrame({"segments": g.size(), "patients": g["patient"].nunique(), "hours": g.size() * 30 / 3600,
                      "seg_with_ecg_sqi": g["vector_10s_ecg_sqi_has"].sum()})
    t["frac_ecg"] = t["seg_with_ecg_sqi"] / t["segments"]
    t.sort_values("segments", ascending=False).to_csv(f"{T}/rhythm_inventory_{name}.csv"); return t
rf = rhythm_tab(df, "full"); rl = rhythm_tab(loc, "local")
out["rhythm_categories_full"] = int(len(rf)); out["rhythm_categories_local"] = int(len(rl))
for name, d in [("full", df), ("local", loc)]:
    af = d[d["event_rhythm"] == "AF"]
    pr = d.groupby("patient")["event_rhythm"].agg(lambda s: set(s))
    out[f"{name}_AF_segments"] = len(af); out[f"{name}_AF_patients"] = int(af["patient"].nunique())
    out[f"{name}_AF_hours"] = len(af) * 30 / 3600
    out[f"{name}_patients_AF_and_nonAF"] = int(pr.apply(lambda s: "AF" in s and len(s - {"AF"}) > 0).sum())
    for r in ["AFL", "AFLUT", "PACED", "AV PACED", "V PACED", "A PACED"]:
        if r in set(d["event_rhythm"]): out[f"{name}_patients_{r}"] = int(d[d["event_rhythm"] == r]["patient"].nunique())
json.dump(out, open(f"{T}/inventory.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000])
print(rf.sort_values("segments", ascending=False).head(30))
