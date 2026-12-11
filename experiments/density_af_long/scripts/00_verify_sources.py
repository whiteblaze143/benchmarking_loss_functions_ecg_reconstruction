"""Stage A file-level verification: manifest, sizes and recorded checksums only.

Does not open or parse any MAT file. Use --rehash to recompute MD5 from file bytes
(no signal or annotation content is interpreted).
"""
import argparse
import csv
import hashlib
from pathlib import Path

DEFAULT_DIR = Path("/data/mithunmanivannan/datasets/zenodo_23921320")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--rehash", action="store_true")
    args = ap.parse_args()
    manifest = args.dir / "provenance/ZENODO_V6_FILE_INTEGRITY_MANIFEST.csv"
    rows = list(csv.DictReader(manifest.read_text().splitlines()))
    ecg = [r for r in rows if r["file"].endswith("_ECG.mat")]
    failures = []
    for r in rows:
        p = args.dir / r["file"]
        if not p.exists():
            failures.append((r["file"], "missing"))
        elif p.stat().st_size != int(r["bytes"]):
            failures.append((r["file"], "size mismatch"))
        elif r["expected_md5"] != r["observed_md5"]:
            failures.append((r["file"], "manifest md5 mismatch"))
        elif args.rehash and md5(p) != r["expected_md5"]:
            failures.append((r["file"], "rehash md5 mismatch"))
    print(f"manifest rows={len(rows)} ecg_files={len(ecg)} failures={len(failures)}")
    for f in failures:
        print("FAIL", *f)
    if len(ecg) != 39 or failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
