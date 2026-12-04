import os, time, hashlib, urllib.request, concurrent.futures
import pandas as pd

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DEST = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
df = pd.read_csv(f"{BASE}/tables/bashar_45_workbook_parsed.csv")
recs = df[["subject_id", "wf_filename"]].drop_duplicates().sort_values(["subject_id", "wf_filename"]).to_records(index=False)

def dl_file(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "cached", os.path.getsize(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for i in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mimic3-validation/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
                expected = r.headers.get("Content-Length")
                if f.tell() == 0 or (expected is not None and f.tell() != int(expected)):
                    raise IOError(f"Incomplete transfer for {url}")
            os.replace(tmp, dst)
            return "downloaded", os.path.getsize(dst)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404", 0
            time.sleep(1.0 * (i + 1))
        except Exception as e:
            time.sleep(1.0 * (i + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    return "failed", 0

# First gather all files to download from master headers
tasks = []
for sid, wf in recs:
    p_dir = wf.split("-")[0]
    rel_dir = f"{p_dir[:3]}/{p_dir}"
    base_url = f"https://physionet.org/files/mimic3wdb-matched/1.0/{rel_dir}/"
    loc_dir = f"{DEST}/{rel_dir}"
    m_hea = f"{loc_dir}/{wf}.hea"
    st, sz = dl_file(base_url + f"{wf}.hea", m_hea)
    if st in ("404", "failed"):
        print(f"WARN master header {wf}: {st}", flush=True)
        continue
    with open(m_hea, "r", encoding="utf-8", errors="ignore") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    hdr0 = lines[0].split()
    if "/" in hdr0[0]:
        for l in lines[1:]:
            seg = l.split()[0]
            if seg == "~":
                continue
            tasks.append((base_url + f"{seg}.hea", f"{loc_dir}/{seg}.hea", int(sid), wf, seg + ".hea"))
            if not seg.endswith("_layout"):
                tasks.append((base_url + f"{seg}.dat", f"{loc_dir}/{seg}.dat", int(sid), wf, seg + ".dat"))
    else:
        tasks.append((base_url + f"{wf}.dat", f"{loc_dir}/{wf}.dat", int(sid), wf, wf + ".dat"))

# Deduplicate file tasks
uniq_tasks = {}
for url, dst, sid, wf, fn in tasks:
    uniq_tasks[dst] = (url, dst, sid, wf, fn)
task_list = list(uniq_tasks.values())
print(f"Total unique files to sync: {len(task_list)}", flush=True)

manifest = []
done = 0
tot_bytes = 0
fails = 0
def worker(t):
    url, dst, sid, wf, fn = t
    st, sz = dl_file(url, dst)
    return {"subject_id": sid, "wf_filename": wf, "file": fn, "status": st, "bytes": sz}

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for res in ex.map(worker, task_list):
        manifest.append(res)
        done += 1
        tot_bytes += res["bytes"]
        if res["status"] == "failed":
            fails += 1
        if done % 200 == 0 or done == len(task_list):
            print(f"[{done}/{len(task_list)}] {tot_bytes/(1024**3):.2f} GB | fails={fails}", flush=True)

mdf = pd.DataFrame(manifest)
mdf.to_csv(f"{BASE}/tables/bashar_45_download_manifest.csv", index=False)
print(f"DONE: {len(mdf)} files, {tot_bytes/(1024**3):.2f} GB, status counts: {mdf['status'].value_counts().to_dict()}", flush=True)
