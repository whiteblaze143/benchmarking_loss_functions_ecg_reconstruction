"""Methodological audit of the labeled AF termination challenge learning set."""
import hashlib
import mmap
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from audit_early_ecg_features import analyze_window
from audit_waveform_eligibility import Waveform

ROOT = Path("/data/mithunmanivannan/datasets/aftdb_1.0.0_learning")
GROUPS = {"n": "N", "s": "S", "t": "T"}


def verify_files(root=ROOT):
    checks = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checks[name] = digest
    for group in GROUPS:
        for index in range(1, 11):
            for ext in ("hea", "dat", "qrs"):
                name = f"{group}{index:02d}.{ext}"
                expected = checks[f"learning-set/{name}"]
                actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"Source checksum mismatch: {name}")
    return 90


def overlap_summary(root=ROOT):
    """Match the complete two-channel digital excerpt against source recordings."""
    source_dir = Path("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference")
    sources = [wfdb.rdheader(str(path.with_suffix(""))) for path in source_dir.glob("*.hea")
               if int(path.stem) <= 75]
    rows = []
    for code, group in GROUPS.items():
        exact = ambiguous = unmatched = 0
        for index in range(1, 11):
            stem = f"{code}{index:02d}"
            excerpt = wfdb.rdheader(str(root / stem))
            waveform = (root / f"{stem}.dat").read_bytes()
            candidates = [source for source in sources
                          if source.fs == excerpt.fs and source.adc_gain == excerpt.adc_gain
                          and source.baseline == excerpt.baseline and source.fmt == excerpt.fmt]
            matches = 0
            for source in candidates:
                with (source_dir / f"{source.record_name}.dat").open("rb") as handle:
                    with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as source_data:
                        position = source_data.find(waveform)
                        while position >= 0:
                            matches += 1
                            position = source_data.find(waveform, position + 1)
            if matches == 1:
                exact += 1
            elif matches > 1:
                ambiguous += 1
            else:
                unmatched += 1
        rows.append(dict(group=group, records=10, unique_waveform_match=exact,
                         multiple_waveform_matches=ambiguous, unmatched=unmatched))
    return pd.DataFrame(rows)


def main():
    verify_files()
    rows = []
    for code, group in GROUPS.items():
        for index in range(1, 11):
            stem = f"{code}{index:02d}"
            record = wfdb.rdrecord(str(ROOT / stem))
            annotation = wfdb.rdann(str(ROOT / stem), "qrs")
            if record.fs != 128 or record.n_sig != 2 or record.sig_len != 7680:
                raise ValueError("Unexpected challenge record shape")
            item = Waveform("LTAFDB", stem, record.fs, record.n_sig,
                            "|".join(record.sig_name), "|".join(record.units), record.sig_len,
                            (ROOT / stem,), True, False, False, False, "WFDB")
            result = analyze_window(item, 0, record.p_signal, annotation.sample)
            rows.append(dict(group=group, **result))
    data = pd.DataFrame(rows)
    summary = data.groupby(["group", "status"], as_index=False).agg(
        records=("status", "size"), median_qrs_agreement=("qrs_agreement", "median"),
        median_template_difference_hz=("template_difference_hz", "median"),
        median_cross_channel_difference_hz=("cross_channel_difference_hz", "median"),
    )
    path = Path(__file__).resolve().parents[1] / "results/aftdb_learning_method_support.csv"
    summary.to_csv(path, index=False)
    overlap_summary().to_csv(path.with_name("aftdb_learning_overlap.csv"), index=False)


if __name__ == "__main__":
    main()
