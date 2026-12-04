"""Stage 3: Header-only expansion audit on all 1,132 AF-enriched patients (825 ind. Primary, 288 ind. Secondary, 19 Bashar-45)."""
import os, re, time, json, datetime, urllib.request, concurrent.futures
import pandas as pd
import numpy as np

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
EXT_PARQ = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit/work/metadata_slim.parquet"
HDR_CACHE = f"{BASE}/work/expansion_headers"
os.makedirs(HDR_CACHE, exist_ok=True)

coh = pd.read_csv(f"{BASE}/tables/mimic3_expansion_1132_cohort.csv")
# Check how many primary patients have >= 1 cumulative hour of BOTH AF and non-AF
coh["ge_1h_both"] = (coh["af_labeled_s"] >= 3600) & (coh["nonaf_labeled_s"] >= 3600)
print("Primary (834) with >=1h both AF & non-AF:", int(coh[(coh["priority_tier"]=="Primary_834") & coh["ge_1h_both"]].shape[0]))
print("Independent Primary (825) with >=1h both AF & non-AF:", int(coh[(coh["priority_tier"]=="Primary_834") & (~coh["in_bashar_45_validation"]) & coh["ge_1h_both"]].shape[0]))

df_ext = pd.read_parquet(EXT_PARQ, columns=["patient", "subject_id", "icustay_id", "record_id", "start_record", "event_time", "event_rhythm", "vector_10s_ecg_sqi_has", "vector_10s_abp_sqi_has"])
df_ext = df_ext[df_ext["patient"].isin(set(coh["patient"]))].copy()

# Map each patient's Ext-PPG records (prefix before '_' e.g. 3000060_0002 -> 3000060)
pat_ext_info = {}
for p, grp in df_ext.groupby("patient"):
    sid = int(grp["subject_id"].iloc[0])
    icustays = grp["icustay_id"].dropna().unique().tolist()
    ext_recs = grp["record_id"].unique().tolist()
    pat_ext_info[sid] = (p, len(icustays), len(ext_recs))

def fetch_text(url):
    for i in range(4):
        try:
            return urllib.request.urlopen(url, timeout=15).read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.5 * (i + 1))
        except Exception:
            time.sleep(0.5 * (i + 1))
    return None

ECG_LEADS = {"II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"}


def constituent_ecg_samples(entries, read_header, fs):
    total = longest = current = missing = 0
    for name, samples in entries:
        if not samples:
            continue
        header = None if name == "~" else read_header(name + ".hea")
        if header is None:
            current = 0
            missing += name != "~"
            continue
        lines = [line.split() for line in header.splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if float(lines[0][2]) != fs or int(lines[0][3]) != samples:
            raise ValueError(f"Constituent clock disagrees with master: {name}")
        if ECG_LEADS.intersection(line[-1] for line in lines[1:1 + int(lines[0][1])]):
            current += samples
            total += samples
            longest = max(longest, current)
        else:
            current = 0
    return total, longest, missing


def audit_expansion_subject(sid):
    sid = int(sid)
    p_dir = f"p{sid:06d}"
    base_url = f"https://physionet.org/files/mimic3wdb-matched/1.0/{p_dir[:3]}/{p_dir}/"
    cpath = f"{HDR_CACHE}/{p_dir}.json"
    if os.path.exists(cpath):
        try:
            cached = json.load(open(cpath))
            if cached["found"] and all("longest_ecg_h" in r and not r["missing_segment_headers"]
                                       for r in cached["records"]):
                return cached
        except Exception:
            pass

    html = fetch_text(base_url)
    if not html:
        res = {"subject_id": sid, "found": False, "records": []}
        json.dump(res, open(cpath, "w"))
        return res

    # Find master headers: pXXXXXX-YYYY-MM-DD-HH-MM.hea (exclude ...n.hea numerics!)
    masters = sorted(set(re.findall(r'href="(p\d{6}-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}\.hea)"', html)))
    # Also parse .dat file sizes for storage estimate
    dat_sizes = {}
    for line in html.splitlines():
        mh = re.search(r'href="([^"]+\.dat)"', line)
        if not mh: continue
        fn = mh.group(1)
        txt = re.sub(r"<[^>]+>", "", line).strip()
        ms = re.search(r"(\d+(?:\.\d+)?[KMG]?)\s*$", txt)
        if ms:
            s = ms.group(1)
            mult = 1
            if s.endswith("K"): mult, s = 1024, s[:-1]
            elif s.endswith("M"): mult, s = 1024**2, s[:-1]
            elif s.endswith("G"): mult, s = 1024**3, s[:-1]
            dat_sizes[fn] = float(s) * mult

    rec_list = []
    for m_fn in masters:
        hea = fetch_text(base_url + m_fn)
        if not hea: continue
        lines = [l.strip() for l in hea.splitlines() if l.strip() and not l.startswith("#")]
        if not lines: continue
        hdr0 = lines[0].split()
        is_multi = "/" in hdr0[0]
        fs = float(hdr0[2])
        nsamp = int(hdr0[3])
        dur_h = (nsamp / fs / 3600.0) if fs > 0 else 0.0
        null_samp = 0
        seg_bytes = 0
        has_ecg_layout = False
        has_abp_layout = False
        has_ppg_layout = False
        if is_multi:
            layout_seg = None
            for l in lines[1:]:
                sp = l.split()
                if sp[0] == "~":
                    null_samp += int(sp[1]) if len(sp) > 1 else 0
                elif sp[0].endswith("_layout"):
                    layout_seg = sp[0]
                else:
                    seg_bytes += dat_sizes.get(sp[0] + ".dat", 0)
            if layout_seg:
                lhea = fetch_text(base_url + layout_seg + ".hea")
                if lhea:
                    chs = {sl.split()[-1] for sl in lhea.splitlines()[1:] if sl.strip() and not sl.startswith("#") and sl.split()}
                    has_ecg_layout = any(c in chs for c in ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"])
                    has_abp_layout = "ABP" in chs
                    has_ppg_layout = "PLETH" in chs
        else:
            chs = {sl.split()[-1] for sl in lines[1:] if sl.strip() and not sl.startswith("#") and sl.split()}
            has_ecg_layout = any(c in chs for c in ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"])
            has_abp_layout = "ABP" in chs
            has_ppg_layout = "PLETH" in chs
            seg_bytes = dat_sizes.get(m_fn[:-4] + ".dat", 0)

        if is_multi:
            entries = [(name, int(samples)) for name, samples, *_ in (line.split() for line in lines[1:])]
            if sum(samples for _, samples in entries) != nsamp:
                print(f"Excluded master with inconsistent constituent lengths: {m_fn}", flush=True)
                continue
            local = f"/data/mithunmanivannan/datasets/mimic3wdb_pilot50/{p_dir[:3]}/{p_dir}"

            def read_segment_header(filename):
                path = os.path.join(local, filename)
                if os.path.isfile(path):
                    with open(path) as stream:
                        return stream.read()
                return fetch_text(base_url + filename)

            try:
                ecg_samples, longest_ecg_samples, missing_headers = constituent_ecg_samples(
                    entries, read_segment_header, fs)
            except ValueError as exc:
                print(f"Excluded master {m_fn}: {exc}", flush=True)
                continue
        else:
            ecg_samples = longest_ecg_samples = nsamp if has_ecg_layout else 0
            missing_headers = 0

        nonnull_h = dur_h - (null_samp / fs / 3600.0 if fs > 0 else 0.0)
        rec_list.append({
            "wf_filename": m_fn[:-4], "duration_h": dur_h, "nonnull_h": nonnull_h,
            "null_h": dur_h - nonnull_h, "has_ecg_layout": has_ecg_layout,
            "has_abp_layout": has_abp_layout, "has_ppg_layout": has_ppg_layout,
            "ecg_h": ecg_samples / fs / 3600,
            "longest_ecg_h": longest_ecg_samples / fs / 3600,
            "missing_segment_headers": missing_headers,
            "est_bytes": seg_bytes
        })

    res = {"subject_id": sid, "found": True, "records": rec_list}
    json.dump(res, open(cpath, "w"))
    return res

sids = sorted(coh["subject_id"].unique())
print(f"Auditing headers for {len(sids)} expansion subjects...", flush=True)
all_res = []
done = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for res in ex.map(audit_expansion_subject, sids):
        all_res.append(res)
        done += 1
        if done % 100 == 0 or done == len(sids):
            print(f"  [{done}/{len(sids)}] audited", flush=True)

rec_rows = []
for res in all_res:
    sid = res["subject_id"]
    for r in res["records"]:
        rec_rows.append({"subject_id": sid, **r})
hrdf = pd.DataFrame(rec_rows)
hrdf.to_csv(f"{BASE}/tables/expansion_1132_master_headers.csv", index=False)

# Patient-level summary merged with cohort
pt_agg = hrdf.groupby("subject_id").agg(
    n_master_records=("wf_filename", "count"),
    total_dur_h=("duration_h", "sum"),
    total_nonnull_h=("nonnull_h", "sum"),
    max_record_nonnull_h=("nonnull_h", "max"),
    max_continuous_ecg_h=("longest_ecg_h", "max"),
    any_ecg=("has_ecg_layout", "any"),
    any_abp=("has_abp_layout", "any"),
    est_gb=("est_bytes", lambda s: s.sum() / (1024**3)),
).reset_index()

m = coh.merge(pt_agg, on="subject_id", how="left")
m.to_csv(f"{BASE}/tables/expansion_1132_header_audit_summary.csv", index=False)

ind_prim = m[(m["priority_tier"] == "Primary_834") & (~m["in_bashar_45_validation"]) & (m["any_ecg"].fillna(False))]
print("\n=== STAGE 3 HEADER-ONLY EXPANSION AUDIT (Independent Primary 825 with ECG) ===")
for h in [6, 12, 24, 48, 72, 168]:
    n_all = int((ind_prim["max_continuous_ecg_h"] >= h).sum())
    n_302 = int(((ind_prim["max_continuous_ecg_h"] >= h) & ind_prim["ge_1h_both"]).sum())
    print(f"  Continuous ECG >= {h:3d} h: {n_all} ind. primary pts | {n_302} with >=1h AF & non-AF chart labels")
print(f"Total est storage for all {len(ind_prim)} ind. primary ECG pts: {ind_prim['est_gb'].sum():.1f} GB")
