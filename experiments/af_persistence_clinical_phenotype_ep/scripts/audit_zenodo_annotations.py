"""Inventory source labels and prepare a blinded transition review packet."""
import json
import os
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd

from audit_fixed_baseline import baseline, parent

matplotlib.use("Agg")
from matplotlib import pyplot as plt

FS = 500
HALF_STRIP = 20
TARGETS = {
    "source_af_interior": 8, "source_nonaf_interior": 8, "source_onset": 8, "source_offset": 8,
    "nonaf_interruption_le_15s": 8, "nonaf_interruption_gt_15_to_30s": 8,
    "unknown_adjacent_to_af": 8,
}


def source_inventory(paths):
    counts = dict(files=0, code0=0, code1=0, nan=0, other=0,
                  rr_annotation_length_match=0, qrs_one_longer=0, matlab_type_only=0)
    for path in paths:
        with h5py.File(path, "r") as record:
            annotation = record["AF_annotation"]
            values = np.asarray(annotation).ravel()
            counts["files"] += 1
            counts["code0"] += int((values == 0).sum())
            counts["code1"] += int((values == 1).sum())
            counts["nan"] += int(np.isnan(values).sum())
            counts["other"] += int((~np.isnan(values) & (values != 0) & (values != 1)).sum())
            counts["rr_annotation_length_match"] += int(record["rr"].size == annotation.size)
            counts["qrs_one_longer"] += int(record["QRSindex"].size == annotation.size + 1)
            counts["matlab_type_only"] += int(set(annotation.attrs) == {"MATLAB_class"})
    return counts


def candidate_centers(intervals):
    for patient, group in intervals.groupby("patient", sort=True):
        record = baseline.collapse_adjacent_intervals(group)
        starts, ends, label = (record[col].to_numpy() for col in ("start_sec", "end_sec", "rhythm"))
        for index, current in enumerate(label):
            left = label[index - 1] if index else None
            right = label[index + 1] if index + 1 < len(label) else None
            duration = ends[index] - starts[index]
            kind = None
            center = (starts[index] + ends[index]) / 2
            if current == "nonAF" and left == right == "AF" and 0 < duration <= 30:
                kind = "nonaf_interruption_le_15s" if duration <= 15 else "nonaf_interruption_gt_15_to_30s"
            elif current == "unknown" and (left == "AF" or right == "AF"):
                kind = "unknown_adjacent_to_af"
                if duration > 30:
                    center = starts[index] if left == "AF" else ends[index]
            elif current == "AF" and left == "nonAF" and duration >= 60:
                yield str(patient).zfill(3), "source_onset", starts[index]
            elif current == "nonAF" and left == "AF" and duration >= 60:
                yield str(patient).zfill(3), "source_offset", starts[index]
            if kind is not None:
                yield str(patient).zfill(3), kind, center
            if current in ("AF", "nonAF") and duration >= 60:
                name = "source_af_interior" if current == "AF" else "source_nonaf_interior"
                yield str(patient).zfill(3), name, center


def select_candidates(candidates, contributors):
    rng = np.random.default_rng(20261216)
    chosen = []
    for name, quota in TARGETS.items():
        subset = candidates.loc[candidates.stratum == name].copy()
        subset = subset.sample(frac=1, random_state=int(rng.integers(0, 2**31)))
        subset = subset.drop_duplicates("patient")
        priority = subset[subset.patient.isin(contributors)].head(quota // 2)
        extras = subset.drop(index=priority.index).head(quota - len(priority))
        chosen.append(pd.concat([priority, extras]))
    return pd.concat(chosen).sample(frac=1, random_state=20261216).reset_index(drop=True)


def make_packet(selected, destination):
    destination.mkdir(mode=0o700, exist_ok=True)
    reviewer = destination / "reviewer_packet"
    reviewer.mkdir(mode=0o700, exist_ok=True)
    selected = selected.copy()
    selected["strip_id"] = [f"ZEN_V6_EXT_{i:03d}" for i in range(1, len(selected) + 1)]
    for row in selected.itertuples():
        with h5py.File(parent.ZDIR / f"{row.patient}_ECG.mat", "r") as record:
            signal = record["ECG"]
            center = int(round(row.center_sec * FS))
            lo, hi = center - HALF_STRIP * FS, center + HALF_STRIP * FS
            if lo < 0 or hi > signal.size:
                raise ValueError("Candidate exceeds waveform bounds")
            samples = np.asarray(signal[0, lo:hi] if signal.shape[0] == 1 else signal[lo:hi, 0]).ravel()
        time = (np.arange(len(samples)) - HALF_STRIP * FS) / FS
        fig, axis = plt.subplots(figsize=(11, 3))
        axis.plot(time, samples, color="#19212b", linewidth=0.65)
        axis.axvline(0, color="#7d8894", linestyle=":", linewidth=0.8)
        axis.set(xlim=(-HALF_STRIP, HALF_STRIP), title=row.strip_id,
                 xlabel="Seconds relative to strip center", ylabel="ECG amplitude (source units)")
        fig.tight_layout()
        fig.savefig(reviewer / f"{row.strip_id}.png", dpi=165)
        plt.close(fig)
    template = reviewer / "review_template.csv"
    if not template.exists():
        fields = ["strip_id", "rhythm_before", "rhythm_after", "confidence_1_to_5", "interpretability",
                  "onset_sec_relative", "offset_sec_relative", "interruption_genuine", "ambiguity_notes"]
        selected[["strip_id"]].reindex(columns=fields).to_csv(template, index=False)
    (reviewer / "REVIEW_INSTRUCTIONS.txt").write_text(
        "Complete an independent review using a copy of the template. The guide at zero is an arbitrary "
        "reference and is not necessarily a rhythm change. Record rhythm before and after, confidence, "
        "interpretability and relative transition times if present. Rhythm options include AF, sinus rhythm, "
        "flutter, other atrial tachycardia, other rhythm or indeterminate. Document ectopy and noise in notes. "
        "If an interruption is visible, indicate whether it appears genuine. Leave unassessable timing blank.\n"
    )
    key = destination / "source_key_private.csv"
    with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
        selected.to_csv(handle, index=False)
    assert len(list(reviewer.glob("ZEN_V6_EXT_*.png"))) == len(selected)
    return selected


def main():
    source = json.loads((parent.ZDIR / "provenance/release_metadata_refetched.json").read_text())
    assert source["id"] == 23921320
    inventory = source_inventory(sorted(parent.ZDIR.glob("*_ECG.mat")))
    assert inventory["files"] == 39
    intervals = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet")
    candidates = pd.DataFrame(candidate_centers(intervals), columns=["patient", "stratum", "center_sec"])
    record_ends = intervals.groupby("patient").end_sec.max()
    record_ends.index = record_ends.index.astype(str).str.zfill(3)
    candidates = candidates[(candidates.center_sec >= HALF_STRIP)
                            & (candidates.center_sec + HALF_STRIP <= candidates.patient.map(record_ends))]
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    long = manifest[(manifest.cohort == "ZENODO") & (manifest.unk_frac_48h <= 0.05 + 1e-9)
                    & manifest.density_unk_as_nonaf_48h.notna()]
    contributors = set(long.raw_patient.value_counts().head(4).index.astype(str).str.zfill(3))
    selected = make_packet(select_candidates(candidates, contributors),
                           parent.MULTI_LOCAL / "blinded_zenodo_adjudication_extension")
    selected["high_contributor"] = selected.patient.isin(contributors)
    summary = selected.groupby("stratum").agg(strips=("strip_id", "size"), patients=("patient", "nunique"),
                                               high_contributor_strips=("high_contributor", "sum")).reset_index()
    summary["expert_review"] = "pending"
    out = Path(__file__).resolve().parents[1] / "results"
    summary.to_csv(out / "zenodo_adjudication_extension_summary.csv", index=False)
    inventory.update(extension_strips=len(selected), extension_patients=selected.patient.nunique())
    pd.DataFrame([inventory]).to_csv(out / "zenodo_annotation_inventory.csv", index=False)


if __name__ == "__main__":
    main()
