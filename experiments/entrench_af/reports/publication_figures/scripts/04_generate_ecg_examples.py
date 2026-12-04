#!/usr/bin/env python3
"""
Stage 04 — Generate Authentic Two-Channel Clinical ECG Examples (ECG01–ECG12).

Loads native two-channel waveforms directly from IRIDIA-AF HDF5, SHDB-AF WFDB,
and LTAFDB WFDB datasets at exact frozen timestamps from run_20261128T042010Z_cc84d8b0.
Never synthesizes waveforms. Uses calibrated axes (6.0-s diagnostic window across
150 mm width = exact 25 mm/s; 3.0-mV channel span across 30 mm height = exact 10 mm/mV),
thin vertical annotation-boundary markers, native channel labels, and maintains
ecg_examples/ecg_case_selection_manifest.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pub_style as ps  # noqa: E402

IRIDIA_DIR = Path("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1")
SHDB_DIR = Path("/data/mithunmanivannan/datasets/shdb_af")
LTAF_DIR = Path("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference")


def read_two_channel_ecg(cohort: str, record_id: str, start_sec: float, end_sec: float) -> Optional[Tuple[np.ndarray, float, List[str], str]]:
    """Read native 2-channel ECG in mV plus sampling rate, channel names, and source path."""
    coh = cohort.upper()
    s0 = max(0, int(round(start_sec * (128.0 if coh == "LTAFDB" else 200.0))))
    s1 = int(round(end_sec * (128.0 if coh == "LTAFDB" else 200.0)))
    if s1 <= s0 + 50:
        return None
    if coh == "LTAFDB":
        rec = wfdb.rdrecord(str(LTAF_DIR / str(record_id)), sampfrom=s0, sampto=s1)
        sig = rec.p_signal[:, :2].astype(np.float64)
        ch = [f"LTAFDB Ch1 ({rec.sig_name[0]})", f"LTAFDB Ch2 ({rec.sig_name[1]})"]
        return sig, float(rec.fs), ch, f"ltafdb/{record_id}"
    if coh == "SHDB":
        rec = wfdb.rdrecord(str(SHDB_DIR / str(record_id).zfill(3)), sampfrom=s0, sampto=s1)
        sig = rec.p_signal[:, :2].astype(np.float64)
        ch = [f"SHDB {rec.sig_name[0]}", f"SHDB {rec.sig_name[1]}"]
        return sig, float(rec.fs), ch, f"shdb_af/{str(record_id).zfill(3)}"
    if coh == "IRIDIA":
        rec_dir = IRIDIA_DIR / "ecg_hdf5" / str(record_id)
        files = sorted(rec_dir.glob("*.h5"))
        parts = []
        cum = 0
        for f in files:
            with h5py.File(f, "r") as h5:
                n = len(h5["ecg"])
                c0, c1 = cum, cum + n
                if s0 < c1 and s1 > c0:
                    a = max(0, s0 - c0)
                    b = min(n, s1 - c0)
                    parts.append(h5["ecg"][a:b, :2])
                cum += n
        if not parts:
            return None
        sig = np.concatenate(parts, axis=0).astype(np.float64)
        return sig, 200.0, ["IRIDIA Lead 1 (Ch1)", "IRIDIA Lead 2 (Ch2)"], f"iridia_af/ecg_hdf5/{record_id}"
    return None


def is_usable_ecg(sig: np.ndarray) -> bool:
    if sig is None or sig.ndim != 2 or sig.shape[1] < 2 or sig.shape[0] < 200:
        return False
    if not np.all(np.isfinite(sig)):
        return False
    ptp = np.ptp(sig, axis=0)
    if not (np.all(ptp > 0.15) and np.all(ptp < 12.0)):
        return False
    # Reject hardware calibration square-waves or flat-segments (>35% exact-zero diffs in either channel)
    for ch in (0, 1):
        d = np.abs(np.diff(sig[:, ch]))
        if float(np.mean(d < 1e-6)) > 0.35:
            return False
    return True


def plot_ecg_example(
    ecg_id: str,
    title_desc: str,
    phenomenon: str,
    cohort: str,
    record_id: str,
    patient_id: str,
    event_time_sec: float,
    left_label: str,
    right_label: str,
    sig_ov: np.ndarray,
    fs: float,
    ch_names: List[str],
    ov_start_sec: float,
    second_marker_sec: Optional[float] = None,
    second_marker_lbl: Optional[str] = None,
    source_manifest: str = "",
) -> Dict[str, Any]:
    """
    Create a two-panel figure:
      Panel A: 30-s rhythm context strip around the annotation boundary.
      Panel B: Calibrated 6.0-s diagnostic 2-channel ECG at EXACT 25 mm/s and 10 mm/mV
               (150 mm axis width for 6.0 s; 30 mm height per 3.0 mV channel).
    """
    # Extract 6.0-s diagnostic strip centered nicely around event_time_sec (usually [t0-2.5, t0+3.5])
    diag_s = event_time_sec - 2.5
    diag_e = diag_s + 6.0
    ov_e = ov_start_sec + sig_ov.shape[0] / fs

    # Ensure diag window lies inside overview buffer
    i0 = max(0, int(round((diag_s - ov_start_sec) * fs)))
    i1 = min(sig_ov.shape[0], i0 + int(round(6.0 * fs)))
    sig_diag = sig_ov[i0:i1]
    t_diag = np.arange(len(sig_diag)) / fs + (ov_start_sec + i0 / fs) - diag_s  # 0 to 6.0 s
    marker_rel_diag = event_time_sec - (ov_start_sec + i0 / fs)

    t_ov = np.arange(len(sig_ov)) / fs + ov_start_sec

    w_mm, h_mm = 178.0, 118.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    # Explicit physical sizing so Panel B axes width = ~150 mm (84.3% of 178 mm) & height = ~60 mm (2 ch x 30 mm)
    axA = fig.add_axes([0.09, 0.67, 0.85, 0.24])
    axB = fig.add_axes([0.09, 0.08, 0.843, 0.508])  # 150.0 mm x 60.0 mm physical -> exact 25 mm/s and 10 mm/mV!

    ps.add_panel_label(axA, "A", x=-0.09, y=1.06)
    ps.add_panel_label(axB, "B", x=-0.09, y=1.04)

    # Panel A: Context strip (normalized dual channel offset)
    c0 = sig_ov[:, 0] - np.median(sig_ov[:, 0])
    c1 = sig_ov[:, 1] - np.median(sig_ov[:, 1])
    span = max(2.2, np.percentile(np.abs(np.concatenate([c0, c1])), 99.5) * 2.2)
    axA.plot(t_ov - event_time_sec, c0 + span * 0.55, color="#111111", lw=0.6)
    axA.plot(t_ov - event_time_sec, c1 - span * 0.55, color="#374151", lw=0.6)
    axA.axvline(0.0, color=ps.COLOR_RECON, lw=1.1, linestyle="-")
    if second_marker_sec is not None and (t_ov[0] <= second_marker_sec <= t_ov[-1]):
        axA.axvline(second_marker_sec - event_time_sec, color=ps.COLOR_NATIVE, lw=1.0, linestyle="--")
        axA.text(second_marker_sec - event_time_sec + 0.3, span * 0.95, second_marker_lbl or "", fontsize=6.5, color=ps.COLOR_NATIVE, va="top")
    axA.axvspan(diag_s - event_time_sec, diag_e - event_time_sec, color="#DCE8F2", alpha=0.45, zorder=0)
    axA.set_xlim(t_ov[0] - event_time_sec, t_ov[-1] - event_time_sec)
    axA.set_ylim(-span * 1.15, span * 1.15)
    axA.set_yticks([-span * 0.55, span * 0.55])
    axA.set_yticklabels(["Ch2", "Ch1"], fontsize=7.0)
    axA.set_xlabel("Time relative to annotation boundary (s; shaded = 6.0-s Panel B window)", fontsize=7.8)
    axA.set_title(f"{ecg_id} — {cohort} {patient_id} ({record_id}): {title_desc}  [{left_label} | {right_label}]", loc="left", fontsize=8.3)

    # Panel B: Calibrated 6.0-s two-channel strip (y from -3.0 to +3.0 mV total -> 6.0 mV across 60 mm = 10 mm/mV!)
    d0 = np.clip(sig_diag[:, 0] - np.median(sig_diag[:, 0]), -1.45, 1.45)
    d1 = np.clip(sig_diag[:, 1] - np.median(sig_diag[:, 1]), -1.45, 1.45)

    # Subtle calibrated grid: 0.2 s (5 mm) & 0.5 mV (5 mm) major; 0.04 s minor x
    axB.set_xlim(0.0, 6.0)
    axB.set_ylim(-3.0, 3.0)
    axB.set_xticks(np.arange(0.0, 6.01, 0.2), minor=True)
    axB.set_xticks(np.arange(0.0, 6.01, 1.0))
    axB.set_yticks(np.arange(-3.0, 3.01, 0.5))
    axB.set_yticklabels(["-1.5", "-1.0", "-0.5", "0.0", "-1.0", "-0.5", "0.0", "0.5", "1.0", "-0.5", "0.0", "0.5", "1.5"][:13] if False else [f"{y:+.1f}" for y in np.arange(-3.0, 3.01, 0.5)])
    axB.grid(True, which="minor", color="#F3F4F6", lw=0.35)
    axB.grid(True, which="major", color="#E5E7EB", lw=0.65)
    axB.axhline(0.0, color="#D1D5DB", lw=0.6)

    axB.plot(t_diag, d0 + 1.5, color="#111111", lw=0.75)
    axB.plot(t_diag, d1 - 1.5, color="#111111", lw=0.75)
    axB.axvline(marker_rel_diag, color=ps.COLOR_RECON, lw=1.15, linestyle="-", zorder=5)
    if second_marker_sec is not None and (diag_s <= second_marker_sec <= diag_e):
        axB.axvline(second_marker_sec - (ov_start_sec + i0 / fs), color=ps.COLOR_NATIVE, lw=1.0, linestyle="--", zorder=5)

    # Clean channel & calibration labels
    axB.text(0.06, 2.75, f"{ch_names[0]} (+1.5 mV offset)", fontsize=7.0, fontweight="bold", color="#111111", va="top")
    axB.text(0.06, -0.25, f"{ch_names[1]} (-1.5 mV offset)", fontsize=7.0, fontweight="bold", color="#111111", va="top")
    axB.text(marker_rel_diag - 0.08, 2.85, left_label, ha="right", va="top", fontsize=6.8, color="#222222", bbox=dict(boxstyle="square,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85))
    axB.text(marker_rel_diag + 0.08, 2.85, right_label, ha="left", va="top", fontsize=6.8, color=ps.COLOR_RECON, bbox=dict(boxstyle="square,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85))

    # 1 mV calibration pulse on left margin (t = 0.05..0.25, y = 0.5..1.5)
    axB.plot([5.65, 5.72, 5.72, 5.88, 5.88, 5.95], [0.5, 0.5, 1.5, 1.5, 0.5, 0.5], color="#222222", lw=0.95)
    axB.text(5.80, 1.62, "1 mV", ha="center", va="bottom", fontsize=6.4, color="#222222")

    axB.set_xlabel(f"Time in calibrated diagnostic strip (s; 25 mm/s paper speed, 10 mm/mV gain, fs = {int(fs)} Hz)", fontsize=8.0)
    axB.set_ylabel("Calibrated amplitude (mV)", fontsize=8.0)

    cap = (
        f"{ecg_id}. Authentic two-channel surface ECG example from {cohort} ({patient_id}, {record_id}, {int(fs)} Hz) illustrating {phenomenon}. "
        f"A, 30-s rhythm context around annotation timestamp t = {event_time_sec:.2f} s ({left_label} -> {right_label}). "
        f"B, Calibrated 6.0-s two-channel diagnostic strip plotted at 25 mm/s and 10 mm/mV vertical gain with vertical reference line at the annotation boundary. "
        f"Rhythm boundary annotations reflect database labels rather than independent invasive electrogram confirmation."
    )
    stem = f"{ecg_id}_{cohort.lower()}_{record_id}"
    manifest_src = ps.PUB_ROOT / "ecg_examples" / "ecg_case_selection_manifest.csv"
    ps.save_pub_figure(fig, "ecg_examples", stem, cap, [ps.RUN_DIR / "stage2/runs_g0.parquet"], "scripts/04_generate_ecg_examples.py", f"{cohort} {patient_id} ({record_id})", w_mm, h_mm)

    return {
        "ecg_id": ecg_id,
        "filename": f"ecg_examples/{stem}.png",
        "cohort": cohort,
        "record_id": str(record_id),
        "patient_id": str(patient_id),
        "phenomenon": phenomenon,
        "event_time_sec": float(event_time_sec),
        "overview_start_sec": float(ov_start_sec),
        "overview_end_sec": float(ov_e),
        "diag_start_sec": float(diag_s),
        "diag_end_sec": float(diag_e),
        "start_sample": int(round(ov_start_sec * fs)),
        "end_sample": int(round(ov_e * fs)),
        "fs_hz": float(fs),
        "preprocessing": "Channel DC-median subtracted only (raw calibrated mV signal, no filtering)",
        "reason_for_selection": title_desc,
        "data_source": source_manifest,
    }


def select_and_build_ecg_gallery() -> None:
    runs = pd.read_parquet(ps.RUN_DIR / "stage2/runs_g0.parquet")
    runs_ko = runs[~runs["boundary_censored_start"].astype(bool)].sort_values(["cohort", "record", "onset_sec"])
    ev = pd.read_parquet(ps.RUN_DIR / "stage4/events_g0.parquet")
    audit = pd.read_csv(ps.RUN_DIR / "aim2/cross_day_mapping_audit.csv")

    manifest_rows: List[Dict[str, Any]] = []
    used_keys = set()

    def try_candidates(cands_df: pd.DataFrame, col_time: str, ecg_id: str, title_desc: str, phenomenon: str,
                       left_fn, right_fn, ov_pre: float = 14.0, ov_post: float = 16.0, second_col: Optional[str] = None, second_lbl: Optional[str] = None) -> bool:
        for r in cands_df.itertuples(index=False):
            t_ev = float(getattr(r, col_time))
            coh = str(r.cohort)
            rec = str(r.record)
            pat = str(r.patient)
            if (coh, rec, int(round(t_ev))) in used_keys:
                continue
            ov_s = max(0.0, t_ev - ov_pre)
            ov_e = t_ev + ov_post
            res = read_two_channel_ecg(coh, rec, ov_s, ov_e)
            if res is None:
                continue
            sig, fs, ch_names, dsrc = res
            if not is_usable_ecg(sig):
                continue
            used_keys.add((coh, rec, int(round(t_ev))))
            sec_t = float(getattr(r, second_col)) if (second_col and pd.notna(getattr(r, second_col))) else None
            row_m = plot_ecg_example(
                ecg_id, title_desc, phenomenon, coh, rec, pat, t_ev,
                left_fn(r), right_fn(r), sig, fs, ch_names, ov_s,
                second_marker_sec=sec_t, second_marker_lbl=second_lbl, source_manifest=dsrc,
            )
            manifest_rows.append(row_m)
            print(f"  [ECG] Built {ecg_id}: {coh} {rec} t={t_ev:.1f}s ({phenomenon})")
            return True
        return False

    # ECG01: Clearly observed AF onset (IRIDIA-AF)
    c1 = runs_ko[(runs_ko["cohort"] == "IRIDIA") & (runs_ko["dur_sec"] >= 600) & (runs_ko["onset_sec"] > 60)]
    try_candidates(c1, "onset_sec", "ECG01", "Clearly observed AF onset", "AF onset after non-AF baseline (IRIDIA-AF)",
                   lambda r: str(r.prev_rhythm_class or "Non-AF"), lambda r: "AF onset")

    # ECG02: Clearly observed AF onset (SHDB-AF)
    c2 = runs_ko[(runs_ko["cohort"] == "SHDB") & (runs_ko["dur_sec"] >= 300) & (runs_ko["onset_sec"] > 60)]
    try_candidates(c2, "onset_sec", "ECG02", "Clearly observed AF onset", "AF onset after sinus baseline (SHDB-AF)",
                   lambda r: str(r.prev_rhythm_class or "Sinus"), lambda r: "AF onset")

    # ECG03: AF offset followed by non-AF rhythm (IRIDIA-AF, >=60 s)
    c3 = ev[(ev["cohort"] == "IRIDIA") & (ev["event"] == 1) & (ev["dur_sec"] >= 120) & (ev["followup_rem_sec"] >= 30) & (ev["sqi_bsqi_postA"].fillna(0) >= 0.70)]
    if c3.empty:
        c3 = ev[(ev["cohort"] == "IRIDIA") & (ev["dur_sec"] >= 60) & (ev["followup_rem_sec"] >= 30)]
    try_candidates(c3, "t0", "ECG03", "AF offset -> non-AF rhythm", "AF offset to non-AF rhythm (IRIDIA-AF)",
                   lambda r: "AF", lambda r: "IRIDIA non-AF")

    # ECG04: AF offset followed by organized atrial tachyarrhythmia (SHDB-AF / LTAFDB ORGANIZED_ATRIAL)
    c4 = ev[(ev["cohort"] == "SHDB") & (ev["next_rhythm_class"] == "ORGANIZED_ATRIAL") & (ev["dur_sec"] >= 30) & (ev["followup_rem_sec"] >= 20)]
    if c4.empty:
        c4 = ev[(ev["cohort"] == "LTAFDB") & (ev["next_rhythm_class"] == "ORGANIZED_ATRIAL") & (ev["dur_sec"] >= 30) & (ev["followup_rem_sec"] >= 20)]
    try_candidates(c4, "t0", "ECG04", "AF offset -> organized atrial rhythm", "AF offset to organized atrial tachyarrhythmia",
                   lambda r: "AF", lambda r: "Organized atrial (OAT)")

    # ECG05: AF offset followed by rapid reinitiation (IRIDIA-AF, gap <= 25s so both boundaries fit overview!)
    c5 = ev[(ev["cohort"] == "IRIDIA") & (ev["event"] == 1) & (ev["time_to_reinit_sec"].between(4.0, 25.0))].copy()
    if c5.empty:
        c5 = ev[(ev["cohort"] == "IRIDIA") & (ev["event"] == 1) & (ev["time_to_reinit_sec"].between(4.0, 60.0))].copy()
    c5["next_on"] = c5["t0"] + c5["time_to_reinit_sec"]
    try_candidates(c5, "t0", "ECG05", "AF offset -> rapid reinitiation", "Rapid post-termination AF reinitiation (IRIDIA-AF)",
                   lambda r: "AF", lambda r: f"Non-AF gap ({r.time_to_reinit_sec:.1f} s)", ov_pre=10.0, ov_post=30.0,
                   second_col="next_on", second_lbl="Next AF onset")

    # ECG06: AF offset followed by rapid reinitiation (LTAFDB, gap 5-18s)
    c6 = ev[(ev["cohort"] == "LTAFDB") & (ev["event"] == 1) & (ev["time_to_reinit_sec"].between(5.0, 18.0)) & (ev["dur_sec"] >= 60)].copy()
    c6["next_on"] = c6["t0"] + c6["time_to_reinit_sec"]
    try_candidates(c6, "t0", "ECG06", "AF offset -> rapid reinitiation", "Rapid post-termination AF reinitiation (LTAFDB)",
                   lambda r: "AF", lambda r: f"Gap ({r.time_to_reinit_sec:.1f} s)", ov_pre=10.0, ov_post=22.0,
                   second_col="next_on", second_lbl="Next AF onset")

    # ECG07: Ventricular rhythm interruption with uncertain atrial activity (LTAFDB)
    c7 = ev[(ev["cohort"] == "LTAFDB") & (ev["next_rhythm_class"] == "VENTRICULAR_OR_ECTOPIC") & (ev["followup_rem_sec"] > 20)]
    try_candidates(c7, "t0", "ECG07", "Ventricular rhythm interruption", "Ventricular rhythm interruption (atrial rhythm uncertain; LTAFDB)",
                   lambda r: "AF", lambda r: "Ventricular label")

    # ECG08: Ventricular rhythm / sinus bradycardia interruption (SHDB-AF / LTAFDB)
    c8 = ev[(ev["cohort"] == "SHDB") & (ev["next_rhythm_class"] == "VENTRICULAR_OR_ECTOPIC") & (ev["followup_rem_sec"] > 15)]
    if c8.empty:
        c8 = ev[(ev["cohort"] == "LTAFDB") & (ev["next_rhythm_class"] == "SINUS_BRADYCARDIA") & (ev["followup_rem_sec"] > 20)]
    try_candidates(c8, "t0", "ECG08", "Ventricular / bradycardia transition", "Annotated non-AF transition",
                   lambda r: "AF", lambda r: str(r.next_rhythm_class).replace("_", " ").title())

    # ECG09: Sustained continuous AF (mid-episode IRIDIA-AF > 6 h)
    c9 = runs_ko[(runs_ko["cohort"] == "IRIDIA") & (runs_ko["dur_sec"] >= 21600)].copy()
    c9["mid_t"] = c9["onset_sec"] + 3600.0
    try_candidates(c9, "mid_t", "ECG09", "Sustained continuous AF", "Sustained uninterrupted AF (>6 h; IRIDIA-AF)",
                   lambda r: "Sustained AF", lambda r: "Sustained AF (t+1h)")

    # ECG10: Multiple discrete episodes within one >=6-h daily reconstruction (IRIDIA record_141 offset)
    c10 = ev[(ev["cohort"] == "IRIDIA") & (ev["record"] == "record_141") & (ev["event"] == 1)]
    try_candidates(c10, "t0", "ECG10", "Fragmented PAF contributing to ≥6-h daily day", "Fragmented PAF episode transition inside ≥6-h day (IRIDIA-AF record_141)",
                   lambda r: "AF run", lambda r: str(r.next_rhythm_class or "Non-AF"))

    # ECG11: Cross-day boundary during continuous bridged AF (test all cross-day AF runs at t=86,400 or 172,800s!)
    cross_recs = list(audit["record"].unique())
    c11 = runs_ko[(runs_ko["cohort"] == "IRIDIA") & (runs_ko["record"].isin(cross_recs)) & (runs_ko["onset_sec"] < 86380.0) & (runs_ko["offset_sec"] > 86420.0)].copy()
    c11["boundary_24h"] = 86400.0
    try_candidates(c11, "boundary_24h", "ECG11", "Cross-day boundary during continuous AF", "24-h observation boundary inside continuous multi-day AF (IRIDIA-AF)",
                   lambda r: "Day 0 AF", lambda r: "Day 1 AF (continuous)")

    # ECG12: Indeterminate / unknown rhythm boundary strictly inside recording (>120 s from start)
    itv = pd.read_parquet(ps.RUN_DIR / "stage1/rhythm_intervals.parquet").sort_values(["cohort", "record", "start_sec"])
    unk_df = itv[(itv["rhythm"].astype(str).str.lower() == "unknown") & (itv["start_sec"] > 120.0) & (itv["dur_sec"] >= 3.0)].copy()
    if unk_df.empty:
        unk_df = itv[(itv["rhythm"].astype(str).str.lower() == "unknown") & (itv["end_sec"] > 120.0)].copy()
        unk_df["t_bound"] = unk_df["end_sec"]
    else:
        unk_df["t_bound"] = unk_df["start_sec"]
    try_candidates(unk_df, "t_bound", "ECG12", "Indeterminate / unknown rhythm transition", "Indeterminate or unannotated rhythm boundary",
                   lambda r: "Known rhythm", lambda r: "Unknown / unannotated")

    man_df = pd.DataFrame(manifest_rows)
    out_man = ps.PUB_ROOT / "ecg_examples" / "ecg_case_selection_manifest.csv"
    out_man.parent.mkdir(parents=True, exist_ok=True)
    man_df.to_csv(out_man, index=False)
    print(f"[04] Saved {len(man_df)} calibrated ECG examples + manifest at {out_man}")


def main() -> None:
    ps.init_pub_style()
    ps.clear_manifest_buffer()
    print("[04] Building authentic 2-channel ECG example library...")
    select_and_build_ecg_gallery()
    m_path = ps.SOURCE_DATA_DIR / "_manifest_ecg.json"
    m_path.write_text(json.dumps(ps.get_manifest_buffer(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
