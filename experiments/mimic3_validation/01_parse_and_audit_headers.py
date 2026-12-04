import os, re, json, time, datetime, concurrent.futures
import openpyxl
import pandas as pd
import urllib.request

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
XLSX = f"{BASE}/data/Annotations_MIMIC_III_batch1.xlsx"
HDR_DIR = f"{BASE}/work/headers"
os.makedirs(HDR_DIR, exist_ok=True)
os.makedirs(f"{BASE}/tables", exist_ok=True)

def to_seconds(v):
    if v is None:
        return None
    if isinstance(v, datetime.datetime):
        # Excel stores durations >= 24h as 1900-01-XX HH:MM:SS (1900-01-01 = 24h)
        return (v - datetime.datetime(1899, 12, 31)).total_seconds()
    if isinstance(v, datetime.timedelta):
        return v.total_seconds()
    if isinstance(v, datetime.time):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6
    if isinstance(v, (int, float)):
        return float(v) * 86400.0
    s = str(v).strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return float(s)

wb = openpyxl.load_workbook(XLSX, data_only=True)
ws = wb["Sheet1"]

rows = []
for r in range(2, ws.max_row + 1):
    af_status = ws.cell(r, 1).value
    sid = ws.cell(r, 2).value
    if sid is None:
        continue
    sid = int(sid)
    for slot, k in [(1, 3), (2, 7), (3, 11)]:
        wf = ws.cell(r, k).value
        if wf is None or not str(wf).strip():
            continue
        wf = str(wf).strip()
        tot_s = to_seconds(ws.cell(r, k + 1).value)
        ons_s = to_seconds(ws.cell(r, k + 2).value)
        off_s = to_seconds(ws.cell(r, k + 3).value)
        rows.append({
            "excel_row": r,
            "af_status": int(af_status),
            "subject_id": sid,
            "slot": slot,
            "wf_filename": wf,
            "total_time_raw": str(ws.cell(r, k + 1).value),
            "total_sec": tot_s,
            "onset_sec": ons_s,
            "offset_sec": off_s,
        })

df = pd.DataFrame(rows)
df.to_csv(f"{BASE}/tables/bashar_45_workbook_parsed.csv", index=False)
print(f"Workbook parsed: {df['subject_id'].nunique()} patients, {len(df)} recording rows, {df['wf_filename'].nunique()} unique WF_FILENAMEs")
print(f"AF+ patients: {df[df['af_status']==1]['subject_id'].nunique()}, AF- patients: {df[df['af_status']==0]['subject_id'].nunique()}")
print(f"Total nominal hours: {df['total_sec'].sum()/3600:.2f} h")
ann = df[df['onset_sec'].notna() & df['offset_sec'].notna()]
print(f"Annotated AF intervals: {len(ann)}, sum duration: {((ann['offset_sec'] - ann['onset_sec']).sum()/3600):.2f} h")

def fetch_text(url):
    for i in range(5):
        try:
            return urllib.request.urlopen(url, timeout=20).read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.6 * (i + 1))
        except Exception:
            time.sleep(0.6 * (i + 1))
    return None

def audit_patient(sid):
    p_dir = f"p{sid:06d}"
    base_url = f"https://physionet.org/files/mimic3wdb-matched/1.0/{p_dir[:3]}/{p_dir}/"
    p_local = f"{HDR_DIR}/{p_dir[:3]}/{p_dir}"
    os.makedirs(p_local, exist_ok=True)
    html = fetch_text(base_url)
    sizes = {}
    if html:
        for line in html.splitlines():
            mh = re.search(r'href="([^"]+)"', line)
            if not mh: continue
            fn = mh.group(1)
            if not (fn.endswith(".hea") or fn.endswith(".dat")): continue
            txt = re.sub(r"<[^>]+>", "", line).strip()
            ms = re.search(r"(\d+(?:\.\d+)?[KMG]?)\s*$", txt)
            if ms:
                s = ms.group(1)
                mult = 1
                if s.endswith("K"): mult, s = 1024, s[:-1]
                elif s.endswith("M"): mult, s = 1024**2, s[:-1]
                elif s.endswith("G"): mult, s = 1024**3, s[:-1]
                sizes[fn] = float(s) * mult

    sub_df = df[df["subject_id"] == sid]
    rec_meta = []
    seg_meta = []
    for rec_row in sub_df.itertuples(index=False):
        wf = rec_row.wf_filename
        wf_pdir = wf.split("-")[0]
        rec_base_url = f"https://physionet.org/files/mimic3wdb-matched/1.0/{wf_pdir[:3]}/{wf_pdir}/"
        rec_p_local = f"{HDR_DIR}/{wf_pdir[:3]}/{wf_pdir}"
        os.makedirs(rec_p_local, exist_ok=True)
        if wf_pdir != p_dir:
            # Update sizes from the actual WF_FILENAME patient folder
            html2 = fetch_text(rec_base_url)
            if html2:
                for line in html2.splitlines():
                    mh = re.search(r'href="([^"]+)"', line)
                    if not mh: continue
                    fn = mh.group(1)
                    if not (fn.endswith(".hea") or fn.endswith(".dat")): continue
                    txt = re.sub(r"<[^>]+>", "", line).strip()
                    ms = re.search(r"(\d+(?:\.\d+)?[KMG]?)\s*$", txt)
                    if ms:
                        s = ms.group(1)
                        mult = 1
                        if s.endswith("K"): mult, s = 1024, s[:-1]
                        elif s.endswith("M"): mult, s = 1024**2, s[:-1]
                        elif s.endswith("G"): mult, s = 1024**3, s[:-1]
                        sizes[fn] = float(s) * mult
        hea = fetch_text(rec_base_url + wf + ".hea")
        if hea is None:
            rec_meta.append({"subject_id": sid, "wf_filename": wf, "found": False})
            continue
        with open(f"{rec_p_local}/{wf}.hea", "w") as f:
            f.write(hea)
        lines = [l.strip() for l in hea.splitlines() if l.strip() and not l.startswith("#")]
        hdr0 = lines[0].split()
        # format: <rec>/<n_segs> <n_sig> <fs> <total_samples> [<base_time> <base_date>]
        rec_fs = float(hdr0[2]) if len(hdr0) > 2 else None
        rec_nsamp = int(hdr0[3]) if len(hdr0) > 3 else None
        base_time = hdr0[4] if len(hdr0) > 4 else None
        base_date = hdr0[5] if len(hdr0) > 5 else None

        is_multi = "/" in hdr0[0]
        rec_bytes = sizes.get(wf + ".hea", 0)
        n_segs = 0
        null_segs = 0
        ecg_segs = 0
        abp_segs = 0
        ppg_segs = 0
        total_seg_samples = 0
        null_samples = 0

        if is_multi:
            # also fetch layout header if present (first segment ending in _layout)
            for l in lines[1:]:
                parts = l.split()
                seg_name = parts[0]
                seg_nsamp = int(parts[1]) if len(parts) > 1 else 0
                total_seg_samples += seg_nsamp
                if seg_name == "~":
                    null_segs += 1
                    null_samples += seg_nsamp
                    seg_meta.append({
                        "subject_id": sid, "wf_filename": wf, "seg_idx": n_segs,
                        "seg_name": "~", "n_samples": seg_nsamp, "is_null": True,
                        "channels": "", "has_ecg": False, "has_abp": False, "has_ppg": False,
                        "dat_bytes": 0, "hea_bytes": 0
                    })
                    n_segs += 1
                    continue
                seg_hea = fetch_text(rec_base_url + seg_name + ".hea")
                dat_b = sizes.get(seg_name + ".dat", 0)
                hea_b = sizes.get(seg_name + ".hea", 0)
                rec_bytes += dat_b + hea_b
                chs = []
                if seg_hea:
                    with open(f"{rec_p_local}/{seg_name}.hea", "w") as f:
                        f.write(seg_hea)
                    slines = [sl.strip() for sl in seg_hea.splitlines() if sl.strip() and not sl.startswith("#")]
                    for sl in slines[1:]:
                        sp = sl.split()
                        if sp:
                            chs.append(sp[-1])
                ch_set = set(chs)
                has_ecg = any(c in ch_set for c in ["II", "V", "AVR", "AVL", "AVF", "I", "III", "MCL1", "ECG"])
                has_abp = "ABP" in ch_set
                has_ppg = "PLETH" in ch_set
                if has_ecg: ecg_segs += 1
                if has_abp: abp_segs += 1
                if has_ppg: ppg_segs += 1
                seg_meta.append({
                    "subject_id": sid, "wf_filename": wf, "seg_idx": n_segs,
                    "seg_name": seg_name, "n_samples": seg_nsamp, "is_null": False,
                    "channels": "|".join(chs), "has_ecg": has_ecg, "has_abp": has_abp, "has_ppg": has_ppg,
                    "dat_bytes": dat_b, "hea_bytes": hea_b
                })
                n_segs += 1
        else:
            # single segment record
            dat_b = sizes.get(wf + ".dat", 0)
            rec_bytes += dat_b
            chs = [l.split()[-1] for l in lines[1:]]
            ch_set = set(chs)
            has_ecg = any(c in ch_set for c in ["II", "V", "AVR", "AVL", "AVF", "I", "III", "MCL1", "ECG"])
            has_abp = "ABP" in ch_set
            has_ppg = "PLETH" in ch_set
            n_segs = 1
            if has_ecg: ecg_segs = 1
            if has_abp: abp_segs = 1
            if has_ppg: ppg_segs = 1
            total_seg_samples = rec_nsamp or 0
            seg_meta.append({
                "subject_id": sid, "wf_filename": wf, "seg_idx": 0,
                "seg_name": wf, "n_samples": total_seg_samples, "is_null": False,
                "channels": "|".join(chs), "has_ecg": has_ecg, "has_abp": has_abp, "has_ppg": has_ppg,
                "dat_bytes": dat_b, "hea_bytes": sizes.get(wf + ".hea", 0)
            })

        rec_meta.append({
            "subject_id": sid, "wf_filename": wf, "found": True,
            "fs": rec_fs, "total_samples": rec_nsamp,
            "header_duration_h": (rec_nsamp / rec_fs / 3600.0) if (rec_nsamp and rec_fs) else None,
            "workbook_duration_h": rec_row.total_sec / 3600.0 if rec_row.total_sec else None,
            "base_time": base_time, "base_date": base_date,
            "is_multi": is_multi, "n_segments": n_segs, "null_segments": null_segs,
            "null_hours": (null_samples / rec_fs / 3600.0) if rec_fs else 0.0,
            "ecg_segments": ecg_segs, "abp_segments": abp_segs, "ppg_segments": ppg_segs,
            "total_bytes": rec_bytes
        })
    return rec_meta, seg_meta

all_rec, all_seg = [], []
sids = sorted(df["subject_id"].unique())
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r_m, s_m in ex.map(audit_patient, sids):
        all_rec.extend(r_m)
        all_seg.extend(s_m)

rdf = pd.DataFrame(all_rec)
sdf = pd.DataFrame(all_seg)
rdf.to_csv(f"{BASE}/tables/bashar_45_header_audit_records.csv", index=False)
sdf.to_csv(f"{BASE}/tables/bashar_45_header_audit_segments.csv", index=False)
print("\n--- HEADER AUDIT SUMMARY ---")
print(f"Found records: {rdf['found'].sum()} / {len(rdf)}")
print(f"Total header duration: {rdf['header_duration_h'].sum():.2f} h (null gap hours: {rdf['null_hours'].sum():.2f} h)")
print(f"Total exact size: {rdf['total_bytes'].sum() / (1024**3):.2f} GB ({len(sdf[~sdf['is_null']])} non-null segments)")
print(f"Segments with ECG: {sdf['has_ecg'].sum()} / {len(sdf[~sdf['is_null']])}")
print(f"Segments with ABP: {sdf['has_abp'].sum()} / {len(sdf[~sdf['is_null']])}")
print(f"Segments with PPG: {sdf['has_ppg'].sum()} / {len(sdf[~sdf['is_null']])}")
