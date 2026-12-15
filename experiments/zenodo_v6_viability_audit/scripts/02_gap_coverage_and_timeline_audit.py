#!/home/mithunmanivannan/.venv/bin/python3
"""
Zenodo v6 (10.5281/zenodo.23921320) Viability Audit — Step 2:
39-Patient Streaming NaN-ECG Gap Audit, Long-RR Contact-Loss Audit, and
Continuous Rhythm Timeline Reconstruction (gap=5s, 10s [primary], 30s).
"""
import os
from pathlib import Path
import warnings
import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "experiments/zenodo_v6_viability_audit"
RES = AUDIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "viability_audit_local"
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

FS = 500.0
CHUNK_SAMPLES = 5_000_000


def read_1d_h5(ds) -> np.ndarray:
    return np.asarray(ds[()], dtype=np.float64).ravel()


def stream_ecg_nan_runs(ecg_ds):
    """Stream ECG dataset in 5M-sample chunks to find all [start_sample, end_sample) NaN intervals."""
    n_tot = int(max(ecg_ds.shape))
    is_row = (ecg_ds.ndim == 2 and ecg_ds.shape[0] == 1)
    is_1d = (ecg_ds.ndim == 1)
    nan_runs = []
    open_start = None
    for s in range(0, n_tot, CHUNK_SAMPLES):
        e = min(n_tot, s + CHUNK_SAMPLES)
        if is_1d:
            chunk = np.asarray(ecg_ds[s:e], dtype=np.float64)
        elif is_row:
            chunk = np.asarray(ecg_ds[0, s:e], dtype=np.float64)
        else:
            chunk = np.asarray(ecg_ds[s:e, 0], dtype=np.float64)
        is_nan = ~np.isfinite(chunk)
        if not np.any(is_nan):
            if open_start is not None:
                nan_runs.append((open_start, s))
                open_start = None
            continue
        if np.all(is_nan):
            if open_start is None:
                open_start = s
            continue
        # Mixed chunk: vectorized run detection
        padded = np.empty(len(is_nan) + 2, dtype=np.int8)
        padded[0] = 1 if open_start is not None else 0
        padded[1:-1] = is_nan.astype(np.int8)
        padded[-1] = 0
        diffs = np.diff(padded)
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        for st, en in zip(starts, ends):
            abs_st = open_start if (st == 0 and open_start is not None) else (s + int(st))
            if en == len(is_nan):
                open_start = abs_st
            else:
                nan_runs.append((abs_st, s + int(en)))
                if st == 0 and open_start is not None:
                    open_start = None
    if open_start is not None:
        nan_runs.append((open_start, n_tot))
    return nan_runs, n_tot


def merge_same_rhythm(starts: np.ndarray, ends: np.ndarray, rhythms: np.ndarray):
    if len(starts) == 0:
        return starts, ends, rhythms
    keep = np.r_[True, rhythms[1:] != rhythms[:-1]]
    grp_starts = starts[keep]
    end_idx = np.r_[np.flatnonzero(keep)[1:] - 1, len(starts) - 1]
    grp_ends = ends[end_idx]
    grp_rhy = rhythms[keep]
    return grp_starts, grp_ends, grp_rhy


def main():
    mat_files = sorted(ZDIR.glob("*_ECG.mat"))
    assert len(mat_files) == 39

    pt_cov_rows = []
    intervals_by_gap = {5: [], 10: [], 30: []}

    for fpath in mat_files:
        sid = fpath.name.split("_")[0]
        with h5py.File(fpath, "r") as f:
            ecg_ds = f["ECG"]
            nan_runs, n_ecg = stream_ecg_nan_runs(ecg_ds)
            qrs = read_1d_h5(f["QRSindex"])
            rr = read_1d_h5(f["rr"])
            ann = read_1d_h5(f["AF_annotation"])

        t_end = n_ecg / FS
        nan_ecg_sec = sum((e - s) / FS for s, e in nan_runs)
        qrs_sec = (qrs - 1.0) / FS
        t0_beat = qrs_sec[:-1]
        t1_beat = qrs_sec[1:]

        # Overlap check with NaN-ECG intervals
        if nan_runs:
            gs = np.array([s / FS for s, _ in nan_runs], dtype=np.float64)
            ge = np.array([e / FS for _, e in nan_runs], dtype=np.float64)
            idx = np.searchsorted(ge, t0_beat, side="right")
            ecg_nan_overlap = (idx < len(gs)) & (gs[np.minimum(idx, len(gs) - 1)] < t1_beat)
        else:
            ecg_nan_overlap = np.zeros(len(t0_beat), dtype=bool)

        lead_edge_sec = float(qrs_sec[0])
        trail_edge_sec = float(t_end - qrs_sec[-1])
        ann_nan_mask = ~np.isfinite(ann)
        rr_invalid = ~np.isfinite(rr)

        rr_gt5 = float(np.sum(rr[rr > 5.0]))
        rr_gt10 = float(np.sum(rr[rr > 10.0]))
        rr_gt30 = float(np.sum(rr[rr > 30.0]))
        rr_gt60 = float(np.sum(rr[rr > 60.0]))

        row_cov = {
            "subject_id": sid,
            "nominal_hours": t_end / 3600.0,
            "n_nan_ecg_runs": len(nan_runs),
            "nan_ecg_hours": nan_ecg_sec / 3600.0,
            "leading_uncovered_sec": lead_edge_sec,
            "trailing_uncovered_sec": trail_edge_sec,
            "n_nan_ann_beats": int(ann_nan_mask.sum()),
            "n_rr_gt5s": int(np.sum(rr > 5.0)),
            "rr_gt5s_hours": rr_gt5 / 3600.0,
            "n_rr_gt10s": int(np.sum(rr > 10.0)),
            "rr_gt10s_hours": rr_gt10 / 3600.0,
            "n_rr_gt30s": int(np.sum(rr > 30.0)),
            "rr_gt30s_hours": rr_gt30 / 3600.0,
            "rr_gt60s_hours": rr_gt60 / 3600.0,
        }

        for gap_s in [5, 10, 30]:
            unk_beat = ann_nan_mask | ecg_nan_overlap | rr_invalid | (rr > float(gap_s))
            # Integer codes for fast merging: 0=nonAF, 1=AF, 2=unknown
            r_code = np.where(unk_beat, 2, np.where(ann == 1.0, 1, 0)).astype(np.int8)

            # Include uncovered leading & trailing edges as unknown
            s_parts = []
            e_parts = []
            c_parts = []
            if lead_edge_sec > 1e-9:
                s_parts.append(np.array([0.0])); e_parts.append(np.array([qrs_sec[0]])); c_parts.append(np.array([2], dtype=np.int8))
            s_parts.append(t0_beat); e_parts.append(t1_beat); c_parts.append(r_code)
            if trail_edge_sec > 1e-9:
                s_parts.append(np.array([qrs_sec[-1]])); e_parts.append(np.array([t_end])); c_parts.append(np.array([2], dtype=np.int8))

            all_s = np.concatenate(s_parts)
            all_e = np.concatenate(e_parts)
            all_c = np.concatenate(c_parts)
            ms, me, mc = merge_same_rhythm(all_s, all_e, all_c)
            durs = me - ms
            assert abs(float(np.sum(durs)) - t_end) < 1e-4, f"Duration mismatch in {sid}"

            af_h = float(np.sum(durs[mc == 1]) / 3600.0)
            nonaf_h = float(np.sum(durs[mc == 0]) / 3600.0)
            unk_h = float(np.sum(durs[mc == 2]) / 3600.0)
            known_h = af_h + nonaf_h

            row_cov[f"gap{gap_s}s_known_hours"] = known_h
            row_cov[f"gap{gap_s}s_unknown_hours"] = unk_h
            row_cov[f"gap{gap_s}s_valid_frac"] = known_h / (t_end / 3600.0)
            row_cov[f"gap{gap_s}s_af_hours"] = af_h
            row_cov[f"gap{gap_s}s_af_burden_known"] = af_h / known_h if known_h > 0 else np.nan
            row_cov[f"gap{gap_s}s_n_af_runs"] = int(np.sum(mc == 1))

            rhy_str = np.where(mc == 1, "AF", np.where(mc == 0, "nonAF", "unknown"))
            intervals_by_gap[gap_s].append(pd.DataFrame({
                "cohort": "ZENODO_V6",
                "patient": sid,
                "record": sid,
                "start_sec": ms,
                "end_sec": me,
                "dur_sec": durs,
                "rhythm": rhy_str,
            }))

        pt_cov_rows.append(row_cov)

    pt_cov_df = pd.DataFrame(pt_cov_rows)
    pt_cov_df.to_csv(LOCAL_OUT / "per_patient_coverage_audit.csv", index=False)
    for gap_s, chunks in intervals_by_gap.items():
        pd.concat(chunks, ignore_index=True).to_parquet(LOCAL_OUT / f"rhythm_intervals_gap{gap_s}s.parquet", index=False)

    # Aggregate cohort-level summary (no patient-level IDs)
    metrics = [
        ("nominal_hours", "Total nominal ECG hours"),
        ("nan_ecg_hours", "Joined NaN-ECG gap hours"),
        ("rr_gt10s_hours", "Long RR (>10s) contact-loss/noise hours"),
        ("gap5s_known_hours", "Known rhythm hours (max_rr_gap=5s)"),
        ("gap5s_valid_frac", "Valid rhythm fraction (max_rr_gap=5s)"),
        ("gap10s_known_hours", "Known rhythm hours (max_rr_gap=10s)"),
        ("gap10s_valid_frac", "Valid rhythm fraction (max_rr_gap=10s)"),
        ("gap10s_af_hours", "AF rhythm hours (max_rr_gap=10s)"),
        ("gap10s_n_af_runs", "Harmonized AF runs count (max_rr_gap=10s)"),
        ("gap30s_known_hours", "Known rhythm hours (max_rr_gap=30s)"),
        ("gap30s_valid_frac", "Valid rhythm fraction (max_rr_gap=30s)"),
    ]
    sum_rows = []
    for col, desc in metrics:
        s = pt_cov_df[col].dropna()
        sum_rows.append({
            "metric": col,
            "description": desc,
            "n_subjects": len(s),
            "total": float(s.sum()) if "hours" in col or "n_af" in col else np.nan,
            "mean": float(s.mean()),
            "median": float(s.median()),
            "q25": float(s.quantile(0.25)),
            "q75": float(s.quantile(0.75)),
            "min": float(s.min()),
            "max": float(s.max()),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(RES / "coverage_and_gap_audit_summary.csv", index=False)
    print("=== COVERAGE AND GAP AUDIT SUMMARY (39 PATIENTS) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
