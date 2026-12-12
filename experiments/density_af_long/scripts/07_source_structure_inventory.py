"""Stage A task 2: MATLAB structural inventory of the 39 Zenodo v6 ECG MAT files.

Records dimensions, dtypes, header/timing fields, index conventions, NaN coverage geometry and the
SET of distinct annotation code values per file. It deliberately records NO label frequencies, AF
episode counts, AF occupancy or any AF-outcome summary. Outputs SOURCE_STRUCTURE_INVENTORY.csv
(local-only, contains per-patient technical details; see .gitignore note in the Stage A report).
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

SRC = Path("/data/mithunmanivannan/datasets/zenodo_23921320")
OUT = SRC / "provenance" / "SOURCE_STRUCTURE_INVENTORY.csv"
CHUNK = 20_000_000


def decode_chars(ds):
    return "".join(chr(int(c)) for c in np.asarray(ds).ravel())


def decode_refs(f, ds):
    out = []
    for ref in np.asarray(ds).ravel():
        obj = f[ref]
        if obj.attrs.get("MATLAB_class") == b"char":
            out.append(decode_chars(obj))
        else:
            out.append(float(np.asarray(obj).ravel()[0]))
    return out


def nan_geometry(ds):
    n = ds.shape[0]
    count = runs = longest = cur = 0
    first_valid = last_valid = None
    for s in range(0, n, CHUNK):
        x = ds[s:s + CHUNK, 0]
        nan = np.isnan(x)
        count += int(nan.sum())
        if (~nan).any():
            idx = np.flatnonzero(~nan)
            if first_valid is None:
                first_valid = s + int(idx[0])
            last_valid = s + int(idx[-1])
        # run accounting across chunk boundaries
        edges = np.flatnonzero(np.diff(np.r_[0, nan.astype(np.int8), 0]))
        starts, ends = edges[0::2], edges[1::2]
        for a, b in zip(starts, ends):
            length = int(b - a)
            if a == 0 and cur > 0:
                cur += length
                longest = max(longest, cur)
                if b != len(x):
                    cur = 0
                continue
            runs += 1
            cur = length if b == len(x) else 0
            longest = max(longest, length)
    return count, runs, longest, first_valid, last_valid


def inventory(path):
    row = {"file": path.name, "bytes": path.stat().st_size}
    with open(path, "rb") as fh:
        row["magic"] = fh.read(19).decode("latin1")
    if not h5py.is_hdf5(path):
        row["format"] = "NOT_HDF5"
        return row
    row["format"] = "MATLAB v7.3 (HDF5)"
    with h5py.File(path, "r") as f:
        row["top_level_vars"] = ";".join(k for k in f if k != "#refs#")
        for name in ("ECG", "QRSindex", "AF_annotation", "rr", "Accelerometer_X"):
            if name in f:
                row[f"{name}_shape"] = "x".join(map(str, f[name].shape))
                row[f"{name}_dtype"] = str(f[name].dtype)
        row["recording_startday"] = decode_chars(f["recording_startday"])
        row["recording_starttime"] = decode_chars(f["recording_starttime"])
        sh = f["signalHeader"]
        labels = decode_refs(f, sh["signal_labels"])
        dims = decode_refs(f, sh["physical_dimension"])
        pmin = decode_refs(f, sh["physical_min"])
        pmax = decode_refs(f, sh["physical_max"])
        sir = decode_refs(f, sh["samples_in_record"])
        row["header_signal_labels"] = "|".join(map(str, labels))
        row["header_physical_dimension"] = "|".join(map(str, dims))
        row["header_physical_min"] = "|".join(map(str, pmin))
        row["header_physical_max"] = "|".join(map(str, pmax))
        row["header_samples_in_record"] = "|".join(map(str, sir))
        row["header_fields"] = ";".join(sh.keys())
        ecg = f["ECG"]
        row["ecg_n"] = ecg.shape[0]
        q = np.asarray(f["QRSindex"][:, 0], dtype=np.float64)
        a = np.asarray(f["AF_annotation"][:, 0], dtype=np.float64)
        rr = np.asarray(f["rr"][:, 0], dtype=np.float64)
        row["qrs_n"] = len(q)
        row["qrs_all_finite"] = bool(np.isfinite(q).all())
        row["qrs_integer_valued"] = bool(np.all(q[np.isfinite(q)] == np.round(q[np.isfinite(q)])))
        row["qrs_strictly_increasing"] = bool(np.all(np.diff(q) > 0))
        row["qrs_min"] = float(np.nanmin(q))
        row["qrs_max"] = float(np.nanmax(q))
        row["qrs_max_le_ecg_n"] = bool(np.nanmax(q) <= ecg.shape[0])
        row["qrs_min_ge_1"] = bool(np.nanmin(q) >= 1)
        row["qrs_min_eq_0"] = bool(np.nanmin(q) == 0)
        row["annotation_len_equals_qrs_n_minus_1"] = bool(len(a) == len(q) - 1)
        row["rr_len_equals_qrs_n_minus_1"] = bool(len(rr) == len(q) - 1)
        row["annotation_distinct_values_no_counts"] = ";".join(
            "nan" if np.isnan(v) else repr(float(v)) for v in np.unique(a[~np.isnan(a)])) + (";nan" if np.isnan(a).any() else "")
        valid = np.isfinite(q[:-1]) & np.isfinite(q[1:]) & np.isfinite(rr)
        diff_s = np.diff(q)[valid[: len(q) - 1]] if len(q) > 1 else np.array([])
        # rr units/consistency: ratio of rr to index-difference (technical timing check only)
        d = (np.diff(q))[: len(rr)][valid[: len(rr)]]
        row["rr_over_index_diff_median"] = float(np.median(rr[valid[: len(rr)]] / d)) if d.size else ""
        nanc, runs, longest, fv, lv = nan_geometry(ecg)
        row["ecg_nan_samples"] = nanc
        row["ecg_nan_runs"] = runs
        row["ecg_longest_nan_run_samples"] = longest
        row["ecg_first_valid_index0"] = fv
        row["ecg_last_valid_index0"] = lv
        row["ref_group_present"] = "#refs#" in f
    return row


def main():
    rows = []
    for i in range(1, 40):
        p = SRC / f"{i:03d}_ECG.mat"
        print(p.name, flush=True)
        rows.append(inventory(p))
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
