"""Stage 4b: Batch-resumable downloader for Pilot-50 into /data/mithunmanivannan/datasets/mimic3wdb_pilot50 with SHA256 & disk guard."""
import os, time, shutil, hashlib, urllib.request, concurrent.futures
import pandas as pd

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DEST = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
pilot = pd.read_csv(f"{BASE}/tables/pilot50_selected_cohort.csv")

def dl_file(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        return "cached", os.path.getsize(dst), h
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for i in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mimic3-pilot50/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk: break
                    f.write(chunk)
                expected = r.headers.get("Content-Length")
                if f.tell() == 0 or (expected is not None and f.tell() != int(expected)):
                    raise IOError(f"Incomplete transfer for {url}")
            os.replace(tmp, dst)
            h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            return "downloaded", os.path.getsize(dst), h
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404", 0, ""
            time.sleep(1.0 * (i + 1))
        except Exception:
            time.sleep(1.0 * (i + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    return "failed", 0, ""

manifest = []
for batch_id in sorted(pilot["batch_id"].unique()):
    free_gb = shutil.disk_usage(DEST).free / (1024**3)
    print(f"\n=== Starting Batch {batch_id} (free on /data: {free_gb:.2f} GB) ===", flush=True)
    if free_gb < 2.0:
        print("ABORT: free space < 2.0 GB", flush=True)
        break
    sub = pilot[pilot["batch_id"] == batch_id]
    tasks = []
    for r in sub.itertuples(index=False):
        sid = int(r.subject_id)
        wf = r.wf_filename
        p_dir = f"p{sid:06d}"
        rel_dir = f"{p_dir[:3]}/{p_dir}"
        base_url = f"https://physionet.org/files/mimic3wdb-matched/1.0/{rel_dir}/"
        loc_dir = f"{DEST}/{rel_dir}"
        st, sz, h = dl_file(base_url + f"{wf}.hea", f"{loc_dir}/{wf}.hea")
        manifest.append({"batch_id": batch_id, "subject_id": sid, "wf_filename": wf, "file": f"{wf}.hea", "status": st, "bytes": sz, "sha256": h})
        if st in ("404", "failed"):
            continue
        with open(f"{loc_dir}/{wf}.hea", "r", encoding="utf-8", errors="ignore") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        if "/" in lines[0].split()[0]:
            for l in lines[1:]:
                seg = l.split()[0]
                if seg == "~": continue
                tasks.append((batch_id, sid, wf, base_url + f"{seg}.hea", f"{loc_dir}/{seg}.hea", f"{seg}.hea"))
                if not seg.endswith("_layout"):
                    tasks.append((batch_id, sid, wf, base_url + f"{seg}.dat", f"{loc_dir}/{seg}.dat", f"{seg}.dat"))
        else:
            tasks.append((batch_id, sid, wf, base_url + f"{wf}.dat", f"{loc_dir}/{wf}.dat", f"{wf}.dat"))

    def worker(t):
        bid, sid, wf, url, dst, fn = t
        st, sz, h = dl_file(url, dst)
        return {"batch_id": bid, "subject_id": sid, "wf_filename": wf, "file": fn, "status": st, "bytes": sz, "sha256": h}

    done, tot_b, fails = 0, 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(worker, tasks):
            manifest.append(res)
            done += 1
            tot_b += res["bytes"]
            if res["status"] in ("failed", "404"): fails += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  Batch {batch_id} [{done}/{len(tasks)}] {tot_b/(1024**3):.2f} GB | fails={fails}", flush=True)

pd.DataFrame(manifest).to_csv(f"{BASE}/tables/pilot50_download_manifest.csv", index=False)
if any(row["status"] in ("failed", "404") for row in manifest):
    raise SystemExit("Download incomplete. See the manifest for failed files.")
if set(pilot["wf_filename"]) - {row["wf_filename"] for row in manifest}:
    raise SystemExit("Download incomplete. Some masters were not attempted.")
print("PILOT-50 DOWNLOAD COMPLETE.", flush=True)
