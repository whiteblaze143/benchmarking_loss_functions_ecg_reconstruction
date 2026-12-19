"""Native/released ECG inventory and landmark-bounded waveform availability."""
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import wfdb

from replay_predictive_uncertainty import parent

ROOT = parent.ZDIR.parent
IRIDIA = ROOT / "iridia_af_8405941_v1.0.1"
WFDB_DIRS = {"SHDB": ROOT / "shdb_af", "LTAFDB": ROOT / "ltafdb_1.0.0_reference"}
WINDOWS = [(0, 30), (0, 60), (60, 120), (120, 180), (180, 240), (240, 300),
           (300, 360), (0, 120), (0, 180), (0, 360)]


@dataclass(frozen=True)
class Waveform:
    cohort: str
    record: str
    fs: float
    channels: int
    leads: str
    units: str
    sample_count: int
    parts: tuple
    beat_source_present: bool
    rhythm_source_present: bool
    date_present: bool
    time_present: bool
    calibration: str
    accelerometry: bool = False


def mat_header(file, field):
    values = []
    for ref in file["signalHeader"][field][:].ravel():
        data = file[ref]
        raw = np.asarray(data).ravel()
        value = "".join(chr(int(code)) for code in raw) if data.attrs.get("MATLAB_class") == b"char" else raw.item()
        values.append(value)
    return values


def build_inventory():
    inventory = {}
    for cohort, root in WFDB_DIRS.items():
        for path in sorted(root.glob("*.hea")):
            header = wfdb.rdheader(str(path.with_suffix("")))
            stem = path.with_suffix("")
            beat = path.with_suffix(".qrs").exists() or (cohort == "LTAFDB" and path.with_suffix(".atr").exists())
            calibration = "wfdb_physical_gain_baseline" if all(gain > 0 for gain in header.adc_gain) else "unverified"
            item = Waveform(cohort, path.stem, header.fs, header.n_sig, "|".join(header.sig_name),
                            "|".join(header.units), header.sig_len, (stem,), beat, path.with_suffix(".atr").exists(),
                            header.base_date is not None, header.base_time is not None, calibration)
            inventory[cohort, path.stem] = item
    calibration = pd.read_csv(IRIDIA / "calibration_exclusion_intervals.csv").set_index(
        ["record_id", "daily_file_index"], verify_integrity=True)
    meta = pd.read_csv(IRIDIA / "iridia-af-metadata-v1.0.1.csv")
    for row in meta.itertuples():
        parts = []
        offset = 0
        for path in sorted((IRIDIA / "ecg_hdf5" / row.record_id).glob("*.h5")):
            index = int(path.stem.rsplit("_", 1)[1])
            with h5py.File(path) as file:
                length, channels = file["ecg"].shape
            cal = calibration.loc[(row.record_id, index)]
            exclusion = (int(cal.excluded_start_sample), int(cal.excluded_end_sample_exclusive))
            parts.append((path, offset, offset + length, exclusion))
            offset += length
        if len(parts) != row.record_files or channels != 2:
            raise ValueError("Unexpected IRIDIA part or channel count")
        item = Waveform("IRIDIA", row.record_id, 200, 2, "I|II", "unverified_HDF5_scale", offset, tuple(parts),
                        True, True, pd.notna(row.record_date), pd.notna(row.record_start_time),
                        "release_descriptor_200Hz; measured_device_prefix_exclusions")
        inventory["IRIDIA", row.record_id] = item
    for path in sorted(parent.ZDIR.glob("*_ECG.mat")):
        with h5py.File(path) as file:
            labels = mat_header(file, "signal_labels")
            index = labels.index("ECG")
            signal = file["ECG"]
            record = path.name.removesuffix("_ECG.mat")
            item = Waveform("ZENODO", record, float(mat_header(file, "samples_in_record")[index]),
                            1, "ECG (orientation undocumented in header)",
                            mat_header(file, "physical_dimension")[index], signal.size, (path,),
                            "QRSindex" in file, "AF_annotation" in file, "recording_startday" in file,
                            "recording_starttime" in file, "MAT_signalHeader_physical_unit",
                            {"Accelerometer_X", "Accelerometer_Y", "Accelerometer_Z"} <= set(file))
            inventory["ZENODO", record] = item
    return inventory


def read_window(item, start, end):
    """Read samples in [start, end) without filtering, padding, or crossing daily breaks."""
    left, right = (int(np.ceil(time * item.fs - 1e-7)) for time in (start, end))
    if left < 0 or right > item.sample_count or left >= right:
        return "outside_waveform", None
    if item.cohort in WFDB_DIRS:
        record = wfdb.rdrecord(str(item.parts[0]), sampfrom=left, sampto=right)
        samples = record.p_signal
    elif item.cohort == "ZENODO":
        with h5py.File(item.parts[0]) as file:
            source = file["ECG"]
            samples = np.asarray(source[0, left:right] if source.shape[0] == 1 else source[left:right, 0])[:, None]
    else:
        parts = [chunk for chunk in item.parts if left >= chunk[1] and right <= chunk[2]]
        if not parts:
            return "daily_boundary", None
        path, offset, _, (excluded_start, excluded_end) = parts[0]
        a, b = left - offset, right - offset
        if a < excluded_end and b > excluded_start:
            return "device_calibration", None
        with h5py.File(path) as file:
            samples = file["ecg"][a:b, :]
    if samples.shape != (right - left, item.channels):
        raise ValueError("ECG read returned an incomplete window")
    return "loaded", samples


def waveform_summary(items):
    records = []
    for waveform in items:
        records.append(dict(
            cohort=waveform.cohort, released_sampling_hz=waveform.fs, channels=waveform.channels,
            lead_labels=waveform.leads, physical_units=waveform.units, calibration=waveform.calibration,
            source_files=len(waveform.parts), beat_sources=int(waveform.beat_source_present),
            rhythm_sources=int(waveform.rhythm_source_present), date_fields=int(waveform.date_present),
            time_fields=int(waveform.time_present), accelerometry_files=int(waveform.accelerometry),
        ))
    keys = ["cohort", "released_sampling_hz", "channels", "lead_labels", "physical_units", "calibration"]
    table = pd.DataFrame(records)
    summary = table.groupby(keys, as_index=False).sum()
    summary["records"] = table.groupby(keys).size().to_numpy()
    return summary


def quality_status(samples):
    if not np.isfinite(samples).all():
        return "nonfinite_samples"
    if (np.ptp(samples, axis=0) == 0).any():
        return "flat_channel"
    return "finite_nonflat"


def main():
    inventory = build_inventory()
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = data[data.is_strict_6h_manifest]
    rows = []
    for row in data.itertuples():
        record = str(row.record)
        if row.cohort in ("SHDB", "ZENODO"):
            record = record.zfill(3)
        if row.cohort == "LTAFDB":
            record = record.zfill(2)
        item = inventory[row.cohort, record]
        status, prefix = read_window(item, row.onset_sec, row.onset_sec + 360)
        for start, end in WINDOWS:
            if prefix is None:
                result, values = read_window(item, row.onset_sec + start, row.onset_sec + end)
            else:
                origin = int(np.ceil(row.onset_sec * item.fs - 1e-7))
                a, b = (int(np.ceil((row.onset_sec + delta) * item.fs - 1e-7)) - origin
                        for delta in (start, end))
                result, values = status, prefix[a:b]
            if values is not None:
                result = quality_status(values)
            rows.append(dict(cohort=row.cohort, patient=row.patient_id, start_sec=start, end_sec=end,
                             status=result, termination_60min=bool(row.terminated and row.remaining_sec <= 3600)))
    out = Path(__file__).resolve().parents[1] / "results"
    waveform_summary(inventory.values()).to_csv(out / "source_ecg_inventory.csv", index=False)
    pd.DataFrame(rows).groupby(["cohort", "start_sec", "end_sec", "status"], as_index=False).agg(
        episodes=("patient", "size"), patients=("patient", "nunique"),
        terminations_60min=("termination_60min", "sum")).to_csv(out / "landmark_ecg_window_support.csv", index=False)


if __name__ == "__main__":
    main()
