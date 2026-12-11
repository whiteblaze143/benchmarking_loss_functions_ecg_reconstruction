"""Stage A file-level verification against the official Zenodo v6 release metadata.

Never parses MAT content. Requires the exact expected filename set, exact byte sizes and
agreement with official release MD5s. With --rehash, MD5 and SHA256 are recomputed from
current file bytes and written to provenance/REHASH_VERIFICATION.csv.
With --fetch-release, official metadata is re-downloaded and compared to the stored copy.
"""
import argparse
import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = Path("/data/mithunmanivannan/datasets/zenodo_23921320")
RECORD_URL = "https://zenodo.org/api/records/23921320"
EXPECTED = {f"{i:03d}_ECG.mat" for i in range(1, 40)} | {"subject_info.xlsx", "LICENSE.txt"}


def digests(path):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            m.update(block)
            s.update(block)
    return m.hexdigest(), s.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--fetch-release", action="store_true")
    args = ap.parse_args()
    prov = args.dir / "provenance"
    stored = json.loads((prov / "zenodo_23921320_release_metadata.json").read_text())
    failures = []
    if args.fetch_release:
        req = urllib.request.Request(RECORD_URL, headers={"User-Agent": "python-urllib/3"})
        with urllib.request.urlopen(req, timeout=60) as r:
            fresh = json.load(r)
        (prov / "release_metadata_refetched.json").write_text(json.dumps(fresh, indent=2) + "\n")
        key = lambda m: {f["key"]: (f["size"], f["checksum"]) for f in m["files"]}
        if key(fresh) != key(stored):
            failures.append(("release_metadata", "refetched file list/sizes/checksums differ from stored copy"))
        if fresh.get("doi") != "10.5281/zenodo.23921320":
            failures.append(("release_metadata", f"unexpected DOI {fresh.get('doi')}"))
        stored = fresh
    official = {f["key"]: f for f in stored["files"]}
    rows = list(csv.DictReader((prov / "ZENODO_V6_FILE_INTEGRITY_MANIFEST.csv").read_text().splitlines()))
    names = [r["file"] for r in rows]
    if len(names) != len(set(names)):
        failures.append(("manifest", "duplicate manifest entries"))
    if set(names) != EXPECTED:
        failures.append(("manifest", f"filename set differs: missing={sorted(EXPECTED - set(names))} extra={sorted(set(names) - EXPECTED)}"))
    out = []
    for name in sorted(EXPECTED):
        p = args.dir / name
        off = official.get(name)
        if off is None:
            failures.append((name, "not in official release"))
            continue
        if not p.exists():
            failures.append((name, "missing"))
            continue
        size_ok = p.stat().st_size == off["size"]
        if not size_ok:
            failures.append((name, f"size {p.stat().st_size} != {off['size']}"))
        md5 = sha = ""
        if args.rehash:
            md5, sha = digests(p)
            if md5 != off["checksum"].removeprefix("md5:"):
                failures.append((name, "rehash md5 != official"))
        out.append({"file": name, "bytes": p.stat().st_size, "official_md5": off["checksum"].removeprefix("md5:"),
                    "fresh_md5": md5, "fresh_sha256": sha, "size_ok": size_ok,
                    "utc": datetime.now(timezone.utc).isoformat()})
    if args.rehash:
        with open(prov / "REHASH_VERIFICATION.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    print(f"expected={len(EXPECTED)} checked={len(out)} rehash={args.rehash} failures={len(failures)}")
    for f in failures:
        print("FAIL", *f)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
