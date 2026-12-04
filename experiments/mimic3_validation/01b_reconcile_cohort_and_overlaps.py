import os, datetime
import pandas as pd
import numpy as np

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DEST = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
df = pd.read_csv(f"{BASE}/tables/bashar_45_workbook_parsed.csv")

# Parse ALL 68 master headers from local mimic3wdb_matched (guaranteed 68/68)
rec_rows = []
seg_rows = []
for row in df.itertuples(index=False):
    wf = row.wf_filename
    wf_pdir = wf.split("-")[0]
    rel_dir = f"{wf_pdir[:3]}/{wf_pdir}"
    m_hea = f"{DEST}/{rel_dir}/{wf}.hea"
    if not os.path.exists(m_hea):
        rec_rows.append({"subject_id": row.subject_id, "wf_pdir": wf_pdir, "wf_filename": wf, "found": False})
        continue
    with open(m_hea, "r", encoding="utf-8", errors="ignore") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    hdr0 = lines[0].split()
    is_multi = "/" in hdr0[0]
    fs = float(hdr0[2])
    nsamp = int(hdr0[3])
    btime = hdr0[4] if len(hdr0) > 4 else None
    bdate = hdr0[5] if len(hdr0) > 5 else None
    start_dt = None
    if btime and bdate:
        try:
            start_dt = datetime.datetime.strptime(f"{bdate} {btime.split('.')[0]}", "%d/%m/%Y %H:%M:%S")
        except Exception:
            pass
    # Also parse from wf_filename: pXXXXXX-YYYY-MM-DD-HH-MM
    if start_dt is None:
        m_dt = "-".join(wf.split("-")[1:])
        try:
            start_dt = datetime.datetime.strptime(m_dt, "%Y-%m-%d-%H-%M")
        except Exception:
            pass

    dur_s = nsamp / fs
    end_dt = start_dt + datetime.timedelta(seconds=dur_s) if start_dt else None

    # Boundary flags for annotated AF interval
    ons, off = row.onset_sec, row.offset_sec
    has_ann = pd.notna(ons) and pd.notna(off)
    touches_start = bool(has_ann and ons <= 1.0)
    touches_end = bool(has_ann and off >= dur_s - 5.0)

    # Parse segments from local headers (already in work/headers or DEST)
    n_segs, null_segs, null_samp = 0, 0, 0
    ecg_s, ii_s, abp_s, ppg_s = 0, 0, 0, 0
    if is_multi:
        cur_samp = 0
        for l in lines[1:]:
            sp = l.split()
            seg = sp[0]
            ssamp = int(sp[1]) if len(sp) > 1 else 0
            if seg == "~":
                null_segs += 1
                null_samp += ssamp
                seg_rows.append({
                    "subject_id": row.subject_id, "wf_filename": wf, "seg_idx": n_segs,
                    "seg_name": "~", "start_sec": cur_samp / fs, "end_sec": (cur_samp + ssamp) / fs,
                    "n_samples": ssamp, "is_null": True, "channels": "", "has_ii": False,
                    "has_ecg": False, "has_abp": False, "has_ppg": False
                })
                cur_samp += ssamp
                n_segs += 1
                continue
            sh = f"{DEST}/{rel_dir}/{seg}.hea"
            if not os.path.exists(sh):
                sh = f"{BASE}/work/headers/{rel_dir}/{seg}.hea"
            chs = []
            if os.path.exists(sh):
                with open(sh, "r", encoding="utf-8", errors="ignore") as sf:
                    slines = [sl.strip() for sl in sf if sl.strip() and not sl.startswith("#")]
                chs = [sl.split()[-1] for sl in slines[1:] if sl.split()]
            cset = set(chs)
            h_ii = "II" in cset
            h_ecg = any(c in cset for c in ["II", "V", "AVR", "AVL", "AVF", "I", "III", "MCL1", "ECG"])
            h_abp = "ABP" in cset
            h_ppg = "PLETH" in cset
            if h_ecg: ecg_s += 1
            if h_ii: ii_s += 1
            if h_abp: abp_s += 1
            if h_ppg: ppg_s += 1
            seg_rows.append({
                "subject_id": row.subject_id, "wf_filename": wf, "seg_idx": n_segs,
                "seg_name": seg, "start_sec": cur_samp / fs, "end_sec": (cur_samp + ssamp) / fs,
                "n_samples": ssamp, "is_null": False, "channels": "|".join(chs), "has_ii": h_ii,
                "has_ecg": h_ecg, "has_abp": h_abp, "has_ppg": h_ppg
            })
            cur_samp += ssamp
            n_segs += 1
    else:
        chs = [l.split()[-1] for l in lines[1:] if l.split()]
        cset = set(chs)
        h_ii = "II" in cset
        h_ecg = any(c in cset for c in ["II", "V", "AVR", "AVL", "AVF", "I", "III", "MCL1", "ECG"])
        h_abp = "ABP" in cset
        h_ppg = "PLETH" in cset
        n_segs = 1
        ecg_s, ii_s, abp_s, ppg_s = int(h_ecg), int(h_ii), int(h_abp), int(h_ppg)
        seg_rows.append({
            "subject_id": row.subject_id, "wf_filename": wf, "seg_idx": 0,
            "seg_name": wf, "start_sec": 0.0, "end_sec": dur_s,
            "n_samples": nsamp, "is_null": False, "channels": "|".join(chs), "has_ii": h_ii,
            "has_ecg": h_ecg, "has_abp": h_abp, "has_ppg": h_ppg
        })

    rec_rows.append({
        "subject_id": row.subject_id, "wf_pdir": wf_pdir,
        "id_mismatch": (f"p{int(row.subject_id):06d}" != wf_pdir),
        "af_status": row.af_status, "slot": row.slot, "wf_filename": wf, "found": True,
        "fs": fs, "total_samples": nsamp, "header_duration_h": dur_s / 3600.0,
        "workbook_duration_h": row.total_sec / 3600.0 if pd.notna(row.total_sec) else None,
        "start_dt": start_dt, "end_dt": end_dt,
        "has_af_ann": has_ann, "onset_sec": ons, "offset_sec": off,
        "ann_touches_start": touches_start, "ann_touches_end": touches_end,
        "n_segments": n_segs, "null_segments": null_segs, "null_hours": null_samp / fs / 3600.0,
        "ecg_segments": ecg_s, "lead_ii_segments": ii_s, "abp_segments": abp_s, "ppg_segments": ppg_s
    })

rdf = pd.DataFrame(rec_rows)
sdf = pd.DataFrame(seg_rows)
rdf.to_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv", index=False)
sdf.to_csv(f"{BASE}/tables/bashar_45_segments_reconciled.csv", index=False)

# Check overlapping recordings per patient
overlaps = []
union_h = 0.0
for sid, grp in rdf[rdf["found"]].groupby("subject_id"):
    ivs = sorted([(r.start_dt, r.end_dt, r.wf_filename) for r in grp.itertuples() if pd.notna(r.start_dt)])
    merged = []
    for s, e, w in ivs:
        if merged and s < merged[-1][1]:
            ov_h = (min(e, merged[-1][1]) - s).total_seconds() / 3600.0
            overlaps.append({"subject_id": sid, "rec1": merged[-1][2], "rec2": w, "overlap_h": ov_h})
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), merged[-1][2] + "+" + w)
        else:
            merged.append((s, e, w))
    union_h += sum((e - s).total_seconds() / 3600.0 for s, e, _ in merged)

print(f"Found records: {rdf['found'].sum()} / {len(rdf)}")
print(f"ID mismatches: {rdf[rdf['id_mismatch']][['subject_id','wf_pdir','wf_filename']].to_dict('records')}")
print(f"Overlapping record pairs: {len(overlaps)} -> {overlaps}")
print(f"Sum header duration: {rdf['header_duration_h'].sum():.2f} h | Non-overlapping union: {union_h:.2f} h | Null gaps: {rdf['null_hours'].sum():.2f} h")
ann_r = rdf[rdf["has_af_ann"]]
print(f"Annotated AF intervals ({len(ann_r)}): touches_start={ann_r['ann_touches_start'].sum()}, touches_end={ann_r['ann_touches_end'].sum()}, both={(ann_r['ann_touches_start'] & ann_r['ann_touches_end']).sum()}")
non_null = sdf[~sdf["is_null"]]
print(f"Non-null segments ({len(non_null)}): ECG={non_null['has_ecg'].sum()}, Lead II={non_null['has_ii'].sum()}, ABP={non_null['has_abp'].sum()}, PPG={non_null['has_ppg'].sum()}")
