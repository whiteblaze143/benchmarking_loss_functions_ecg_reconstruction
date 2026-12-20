from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import h5py

from .metrics import normalize_intervals


@dataclass
class RecordingRecord:
    cohort: str
    record_id: str
    patient_id: str
    duration_s: float
    intervals: pd.DataFrame  # columns: start_s, end_s, state in {'AF', 'NON_AF', 'UNKNOWN'}
    metadata: Dict[str, object] = field(default_factory=dict)


def _clean_aux_token(aux: str) -> str:
    return str(aux).replace("\x00", "").strip().upper()


def _map_wfdb_rhythm_token(token: str, atach_mode: str = "non_af") -> Optional[str]:
    """
    Maps WFDB aux_note rhythm tokens to {'AF', 'NON_AF', 'UNKNOWN'}.
    atach_mode controls handling of (AFL / (AT / (SVTA:
      - 'non_af':   treat atrial flutter/tachycardia as NON_AF (reproduces naive rule)
      - 'af_equiv': treat (AFL and (AT as AF-equivalent atrial tachyarrhythmia
      - 'unknown':  treat (AFL and (AT as UNKNOWN (censors transition cleanly)
    """
    t = _clean_aux_token(token)
    if not t.startswith("("):
        return None
    if t.startswith("(AFIB"):
        return "AF"
    if t.startswith("(AFL") or t.startswith("(AT") or t.startswith("(SVTA"):
        if atach_mode == "af_equiv":
            return "AF"
        if atach_mode == "unknown":
            return "UNKNOWN"
        return "NON_AF"
    if t in {"(N", "(NSR", "(SBR", "(AB", "(B", "(IVR", "(T", "(VT", "(NOD", "(PAT", "(P", "(PREX"}:
        return "NON_AF"
    return "UNKNOWN"


def load_wfdb_cohort(
    root_dir: Path,
    cohort_name: str,
    atach_mode: str = "non_af",
    exclude_record_ids: Optional[set] = None,
    additional_csv: Optional[Path] = None,
) -> List[RecordingRecord]:
    """
    Loads PhysioNet WFDB cohorts (LTAFDB v1.0.0 and SHDB-AF v1.0.1) using manually
    reviewed .atr annotations (never unaudited .qrs files). Links Subject_ID and
    clinical covariates when AdditionalData.csv is present.
    """
    import wfdb

    exclude_record_ids = exclude_record_ids or set()
    meta_map: Dict[str, Dict[str, object]] = {}
    if additional_csv is not None and additional_csv.exists():
        mdf = pd.read_csv(additional_csv)
        id_col = "Data_ID" if "Data_ID" in mdf.columns else mdf.columns[0]
        for row in mdf.to_dict(orient="records"):
            raw_id = str(row[id_col]).strip()
            rid = raw_id.zfill(3) if raw_id.isdigit() else raw_id
            meta_map[rid] = row

    atr_files = sorted(root_dir.rglob("*.atr"))
    records: List[RecordingRecord] = []

    for atr_path in atr_files:
        rec_stem = atr_path.with_suffix("")
        rec_id = atr_path.stem
        if rec_id in exclude_record_ids or rec_id.lstrip("0") in exclude_record_ids:
            continue
        if not rec_stem.with_suffix(".hea").exists():
            continue

        hdr = wfdb.rdheader(str(rec_stem))
        fs = float(hdr.fs)
        dur_s = float(hdr.sig_len) / fs
        ann = wfdb.rdann(str(rec_stem), "atr")

        events: List[Tuple[float, str]] = []
        for samp, aux in zip(ann.sample, ann.aux_note):
            mapped = _map_wfdb_rhythm_token(aux, atach_mode=atach_mode)
            if mapped is not None:
                t_s = float(np.clip(samp / fs, 0.0, dur_s))
                events.append((t_s, mapped))

        if not events:
            continue

        events.sort(key=lambda x: x[0])
        dedup: List[Tuple[float, str]] = []
        for t_s, st in events:
            if dedup and abs(t_s - dedup[-1][0]) <= 1e-6:
                dedup[-1] = (t_s, st)
            else:
                dedup.append((t_s, st))

        rows = []
        if dedup[0][0] > 1e-3:
            rows.append((0.0, dedup[0][0], "UNKNOWN"))
        for k in range(len(dedup)):
            s = dedup[k][0]
            e = dedup[k + 1][0] if k + 1 < len(dedup) else dur_s
            if e > s + 1e-6:
                rows.append((s, e, dedup[k][1]))

        intervals = normalize_intervals(pd.DataFrame(rows, columns=["start_s", "end_s", "state"]))
        rec_meta = meta_map.get(rec_id, meta_map.get(rec_id.zfill(3), {}))

        if "Subject_ID" in rec_meta and pd.notna(rec_meta["Subject_ID"]):
            pid = f"{cohort_name}_SUBJ_{rec_meta['Subject_ID']}"
        else:
            pid = f"{cohort_name}_{rec_id}"

        records.append(
            RecordingRecord(
                cohort=cohort_name,
                record_id=f"{cohort_name}_{rec_id}",
                patient_id=pid,
                duration_s=dur_s,
                intervals=intervals,
                metadata=rec_meta,
            )
        )
    return records


def iridia_absolute_seconds(file_index: int, sample_index: int, lengths: List[int], fs: float) -> float:
    """Convert a released local file/sample index using actual preceding file lengths."""
    if file_index < 0 or file_index >= len(lengths):
        raise IndexError('IRIDIA file index outside available ECG chunks')
    if sample_index < 0 or sample_index > lengths[file_index]:
        raise ValueError('IRIDIA sample index outside ECG chunk')
    return float((sum(lengths[:file_index]) + sample_index) / fs)


def overlay_unknown(intervals: pd.DataFrame, gaps: List[Tuple[float, float]], duration: float) -> pd.DataFrame:
    """Mark known calibration exclusions UNKNOWN, including overlaps with AF."""
    gaps = [(max(0., a), min(duration, b)) for a, b in gaps if b > a]
    points = sorted({0., duration} | {x for s, e, _ in intervals.itertuples(index=False, name=None) for x in (s, e)} | {x for a, b in gaps for x in (a, b)})
    src = list(intervals.itertuples(index=False, name=None));rows=[];i=0
    for a,b in zip(points[:-1],points[1:]):
        if b<=a:continue
        while i < len(src) and src[i][1] <= a+1e-9:i+=1
        if i >= len(src) or src[i][0] > a+1e-6 or src[i][1] < b-1e-6:raise ValueError('IRIDIA interval coverage gap')
        state='UNKNOWN' if any(x < b-1e-9 and y > a+1e-9 for x,y in gaps) else src[i][2]
        rows.append((a,b,state))
    return normalize_intervals(pd.DataFrame(rows,columns=['start_s','end_s','state']))


def load_iridia_af(root_dir: Path, fs_default: float = 200.0) -> List[RecordingRecord]:
    """
    Loads IRIDIA-AF (Gilon et al., Sci Data 2023; Zenodo 8405941).
    - Respects record_seconds (noise-trimmed duration) and initial 30 s calibration phase.
    - Cross-checks parsed AF durations against CSV duration column if present.
    """
    meta_candidates = [
        p for p in root_dir.rglob("*metadata*.csv")
        if "ecg_labels" not in p.name.lower() and "rr_labels" not in p.name.lower()
    ]
    if not meta_candidates:
        raise FileNotFoundError(f"Could not locate IRIDIA-AF metadata CSV inside {root_dir}")
    meta_df = pd.read_csv(meta_candidates[0])

    rec_col = next(c for c in meta_df.columns if "record_id" in c.lower() or c.lower() == "record")
    pat_col = next(c for c in meta_df.columns if "patient_id" in c.lower() or c.lower() == "patient")
    sec_col = next((c for c in meta_df.columns if "record_seconds" in c.lower()), None)
    fs_col = next((c for c in meta_df.columns if "freq" in c.lower() or c.lower() == "fs"), None)

    records: List[RecordingRecord] = []
    label_index = {p.parent.name: p for p in root_dir.rglob("*ecg_labels*.csv")}
    calib_path = root_dir / 'calibration_exclusion_intervals.csv'
    if not calib_path.exists():
        raise FileNotFoundError(f'Missing explicit IRIDIA calibration audit: {calib_path}')
    calib = pd.read_csv(calib_path)

    for row in meta_df.to_dict(orient="records"):
        rid = str(row[rec_col]).strip()
        pid = f"IRIDIA_{row[pat_col]}"
        fs = float(row[fs_col]) if (fs_col and pd.notna(row[fs_col])) else fs_default
        dur_s = float(row[sec_col]) if (sec_col and pd.notna(row[sec_col])) else np.nan
        chunks = sorted((root_dir / 'ecg_hdf5' / rid).glob('*.h5'))
        if not chunks:
            raise FileNotFoundError(f'Missing ECG chunk metadata for IRIDIA {rid}')
        lengths=[]
        for chunk in chunks:
            with h5py.File(chunk,'r') as h5:
                lengths.append(len(h5['ecg']))
        # record_seconds is integer-truncated in the released metadata.
        if np.isfinite(dur_s) and abs(sum(lengths)/fs-dur_s)>1.0+1e-6:
            raise ValueError(f'IRIDIA chunk duration mismatch for {rid}')

        lbl_path = label_index.get(rid)
        if lbl_path is None:
            matches = list(root_dir.rglob(f"*{rid}*ecg_labels*.csv"))
            lbl_path = matches[0] if matches else None
        if lbl_path is None:
            raise FileNotFoundError(f"Missing ECG label file for IRIDIA record {rid}")

        ldf = pd.read_csv(lbl_path)
        af_spans: List[Tuple[float, float]] = []
        cols_lower = {c.lower(): c for c in ldf.columns}
        dur_check_col = next((c for c in ldf.columns if "af_duration" in c.lower()), None)

        for erow in ldf.to_dict(orient="records"):
            if "start_file_index" in cols_lower and "end_file_index" in cols_lower:
                sf = int(erow[cols_lower["start_file_index"]])
                ef = int(erow[cols_lower["end_file_index"]])
                sq_col = next(
                    c for c in ldf.columns
                    if "start" in c.lower() and ("qrs" in c.lower() or "idx" in c.lower() or "index" in c.lower()) and "file" not in c.lower()
                )
                eq_col = next(
                    c for c in ldf.columns
                    if "end" in c.lower() and ("qrs" in c.lower() or "idx" in c.lower() or "index" in c.lower()) and "file" not in c.lower()
                )
                s_s = iridia_absolute_seconds(sf, int(erow[sq_col]), lengths, fs)
                e_s = iridia_absolute_seconds(ef, int(erow[eq_col]), lengths, fs)
            elif "start_seconds" in cols_lower and "end_seconds" in cols_lower:
                s_s = float(erow[cols_lower["start_seconds"]])
                e_s = float(erow[cols_lower["end_seconds"]])
            else:
                raise KeyError(f"Unrecognized IRIDIA-AF label columns in {lbl_path}: {list(ldf.columns)}")

            if dur_check_col is not None and pd.notna(erow[dur_check_col]):
                csv_dur = float(erow[dur_check_col])
                if abs((e_s - s_s) - csv_dur) > 5.0:
                    warnings.warn(
                        f"IRIDIA {rid}: parsed duration ({e_s - s_s:.1f}s) differs from {dur_check_col} ({csv_dur:.1f}s); "
                        "verify sample-index vs. datetime columns against existing repo loader."
                    )

            if np.isfinite(dur_s):
                s_s = float(np.clip(s_s, 0.0, dur_s))
                e_s = float(np.clip(e_s, 0.0, dur_s))
            if e_s > s_s + 1e-6:
                af_spans.append((s_s, e_s))

        if not np.isfinite(dur_s):
            dur_s = max([e for _, e in af_spans], default=86400.0)

        af_spans.sort()
        rows = []
        cal_end = min(30.0, dur_s)
        if cal_end > 0.0:
            rows.append((0.0, cal_end, "UNKNOWN"))
        cursor = cal_end
        for s_s, e_s in af_spans:
            cs = max(cursor, s_s)
            if cs > cursor + 1e-6:
                rows.append((cursor, cs, "NON_AF"))
            if e_s > cs + 1e-6:
                rows.append((cs, e_s, "AF"))
                cursor = e_s
        if dur_s > cursor + 1e-6:
            rows.append((cursor, dur_s, "NON_AF"))

        intervals = normalize_intervals(pd.DataFrame(rows, columns=["start_s", "end_s", "state"]))
        c = calib[calib.record_id.astype(str)==rid]
        if c.empty:
            raise ValueError(f'Missing per-record calibration exclusions for {rid}')
        exclusions = [(float(x.excluded_start_sample)/fs,float(x.excluded_end_sample_exclusive)/fs) for x in c.itertuples(index=False)]
        intervals = overlay_unknown(intervals, exclusions, dur_s)
        records.append(
            RecordingRecord(
                cohort="IRIDIA-AF",
                record_id=f"IRIDIA_{rid}",
                patient_id=pid,
                duration_s=dur_s,
                intervals=intervals,
                metadata=row,
            )
        )
    return records


def load_all_three_cohorts(
    iridia_dir: Path,
    shdb_dir: Path,
    ltafdb_dir: Path,
    atach_mode: str = "non_af",
) -> List[RecordingRecord]:
    """Loads IRIDIA-AF (167/152), SHDB-AF v1.0.1 (98/93, excluding 016 & 030), and LTAFDB (84/84)."""
    shdb_csv = next(shdb_dir.rglob("AdditionalData.csv"), None)
    iridia = load_iridia_af(iridia_dir)
    shdb = load_wfdb_cohort(
        shdb_dir,
        cohort_name="SHDB-AF",
        atach_mode=atach_mode,
        exclude_record_ids={"016", "16", "030", "30"},
        additional_csv=shdb_csv,
    )
    ltaf = load_wfdb_cohort(ltafdb_dir, cohort_name="LTAFDB", atach_mode=atach_mode)
    return iridia + shdb + ltaf
