#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 2:
Unified Four-Cohort Harmonized Episode Feature Pipeline (IRIDIA, LTAFDB, SHDB, ZENODO),
100% Holter Parity Verification, Section 4.4 Denominator Sensitivity Bounds,
Multi-Lookback / Multi-Landmark / Multi-Horizon Caching, and
40-Strip Stratified Blinded ECG Adjudication Sample Extraction.
"""
import json
import os
import sys
from pathlib import Path
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
MAN = EXT / "manifests"
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
LOCAL_OUT = ZDIR / "four_cohort_extension_local"
BLIND_DIR = LOCAL_OUT / "blinded_ecg_adjudication_sample"
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
BLIND_DIR.mkdir(parents=True, exist_ok=True)
MAN.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

FS_Z = 500.0
SOS_BP = butter(4, [0.5, 40.0], btype="bandpass", fs=FS_Z, output="sos")


def clip_window_intervals(iv_df: pd.DataFrame, w0: float, w1: float):
    """Clip intervals to [w0, w1) and return AF, nonAF, unknown durations plus shifted AF/unk sub-intervals."""
    s = np.maximum(iv_df["start_sec"].values, w0)
    e = np.minimum(iv_df["end_sec"].values, w1)
    m = e > s
    if not np.any(m):
        return 0.0, 0.0, w1 - w0, [], []
    s, e, rhy = s[m], e[m], iv_df["rhythm"].values[m]
    durs = e - s
    af_s = float(np.sum(durs[rhy == "AF"]))
    nonaf_s = float(np.sum(durs[rhy == "nonAF"]))
    unk_s = float(np.sum(durs[rhy == "unknown"]))
    af_ivs = [(float(a - w0), float(b - w0)) for a, b, r in zip(s, e, rhy) if r == "AF"]
    unk_ivs = [(float(a - w0), float(b - w0)) for a, b, r in zip(s, e, rhy) if r == "unknown"]
    return af_s, nonaf_s, unk_s, af_ivs, unk_ivs


def merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    ivs_s = sorted(ivs)
    out = [ivs_s[0]]
    for a, b in ivs_s[1:]:
        if a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def compute_known_concat_density(iv_df: pd.DataFrame, w0: float, w1: float) -> float:
    """Concatenate only known (AF or nonAF) intervals in [w0, w1) and compute exact Charitos density."""
    s = np.maximum(iv_df["start_sec"].values, w0)
    e = np.minimum(iv_df["end_sec"].values, w1)
    rhy = iv_df["rhythm"].values
    m = (e > s) & (rhy != "unknown")
    if not np.any(m):
        return np.nan
    s, e, rhy = s[m], e[m], rhy[m]
    cur_t = 0.0
    af_c = []
    for a, b, r in zip(s, e, rhy):
        d = float(b - a)
        if r == "AF":
            af_c.append((cur_t, cur_t + d))
        cur_t += d
    if cur_t <= 0.0:
        return np.nan
    af_m = merge_intervals(af_c)
    b_k = sum(b - a for a, b in af_m) / cur_t
    if b_k <= 1e-12 or b_k >= 1.0 - 1e-12:
        return np.nan
    return float(exact_density(af_m, cur_t))


def extract_episodes_from_intervals(
    iv_all: pd.DataFrame,
    lookback_sec: float = 21600.0,
    landmark_sec: float = 360.0,
    horizon_sec: float = 3600.0,
    max_unk_frac: float = 0.0,
    bridge_gap_sec: float = 0.0,
    compute_denom_bounds: bool = False,
) -> pd.DataFrame:
    """Extract canonical landmark episodes and historical features from continuous rhythm_intervals."""
    rows = []
    for (coh, pt, rec), g_raw in iv_all.groupby(["cohort", "patient", "record"], sort=True):
        g_raw = g_raw.sort_values("start_sec").reset_index(drop=True)
        # First collapse immediately adjacent identical-rhythm segments (0-gap canonical merge)
        merged_rows = []
        for _, rr_row in g_raw.iterrows():
            s_v, e_v, rhy_v = float(rr_row["start_sec"]), float(rr_row["end_sec"]), str(rr_row["rhythm"])
            if merged_rows and merged_rows[-1]["rhythm"] == rhy_v and abs(s_v - merged_rows[-1]["end_sec"]) <= 1e-5:
                merged_rows[-1]["end_sec"] = max(merged_rows[-1]["end_sec"], e_v)
                merged_rows[-1]["dur_sec"] = merged_rows[-1]["end_sec"] - merged_rows[-1]["start_sec"]
            else:
                merged_rows.append({"start_sec": s_v, "end_sec": e_v, "dur_sec": e_v - s_v, "rhythm": rhy_v})
        g = pd.DataFrame(merged_rows)
        rec_start = float(g["start_sec"].min())
        rec_end = float(g["end_sec"].max())

        # Build AF runs (canonical g0 or sensitivity g30s/g60s bridging ONLY nonAF gaps <= bridge_gap_sec, NEVER unknown!)
        af_runs = []
        for idx_r in range(len(g)):
            if g.loc[idx_r, "rhythm"] != "AF":
                continue
            s_cur = float(g.loc[idx_r, "start_sec"])
            e_cur = float(g.loc[idx_r, "end_sec"])
            pre_r = g.loc[idx_r - 1, "rhythm"] if idx_r > 0 else "START"
            post_r = g.loc[idx_r + 1, "rhythm"] if idx_r + 1 < len(g) else "BOUNDARY_END"
            if bridge_gap_sec > 0.0 and af_runs:
                prev = af_runs[-1]
                # Bridge ONLY if intervening interval(s) are strictly nonAF with total gap <= bridge_gap_sec
                gap_s = s_cur - prev["offset_sec"]
                if gap_s <= bridge_gap_sec + 1e-9 and prev["post_rhythm"] == "nonAF" and pre_r == "nonAF":
                    prev["offset_sec"] = e_cur
                    prev["dur_sec"] = e_cur - prev["onset_sec"]
                    prev["post_rhythm"] = post_r
                    continue
            af_runs.append({
                "run_ord_in_rec": len(af_runs) + 1,
                "onset_sec": s_cur,
                "offset_sec": e_cur,
                "dur_sec": e_cur - s_cur,
                "pre_rhythm": pre_r,
                "post_rhythm": post_r,
            })

        for r_idx, run in enumerate(af_runs):
            t0 = run["onset_sec"]
            t1 = run["offset_sec"]
            dur = run["dur_sec"]
            known_onset = (run["pre_rhythm"] == "nonAF")
            if not known_onset or dur <= landmark_sec:
                continue
            if t0 - rec_start < lookback_sec - 1e-6:
                continue

            w0, w1 = t0 - lookback_sec, t0
            af_s, nonaf_s, unk_s, af_ivs, unk_ivs = clip_window_intervals(g, w0, w1)
            unk_frac = unk_s / lookback_sec
            if unk_frac > max_unk_frac + 1e-9:
                continue

            known_s = af_s + nonaf_s
            b_full = af_s / lookback_sec
            b_known = af_s / known_s if known_s > 0 else np.nan
            hist_cov = known_s / lookback_sec
            af_m = merge_intervals(af_ivs)
            n_runs_w = len(af_m)
            d_strict = exact_density(af_m, lookback_sec) if (0.0 < b_full < 1.0) else np.nan
            rec_sec = (lookback_sec - af_m[-1][1]) if n_runs_w > 0 else np.nan
            log_rec = float(np.log1p(rec_sec)) if np.isfinite(rec_sec) else float(np.log1p(lookback_sec))
            long_share = (max(b - a for a, b in af_m) / af_s) if (n_runs_w > 0 and af_s > 0) else np.nan

            last_dur = af_runs[r_idx - 1]["dur_sec"] if r_idx > 0 else np.nan
            has_prior = 1.0 if np.isfinite(last_dur) else 0.0
            log_last_dur = float(np.log1p(last_dur)) if np.isfinite(last_dur) else 0.0

            terminated = (run["post_rhythm"] == "nonAF")
            rem_sec = dur - landmark_sec
            ev_H = bool(terminated and rem_sec <= horizon_sec)
            cens_before_H = bool((not terminated) and rem_sec < horizon_sec)
            resolved_H = bool(ev_H or ((not ev_H) and (not cens_before_H)))
            cens_reason = "observed_termination" if terminated else ("unknown_gap" if run["post_rhythm"] == "unknown" else "recording_end_or_boundary")

            # Use cohort-prefixed patient_id globally while keeping raw patient for Holter parity
            prefixed_pt = f"{coh}:{pt}"
            rec_out = {
                "cohort": coh,
                "patient": prefixed_pt,
                "patient_id": prefixed_pt,
                "raw_patient": pt,
                "record": rec,
                "recording_id": f"{coh}:{rec}",
                "recording_start": rec_start,
                "recording_end": rec_end,
                "run_id": f"{rec}_r{run['run_ord_in_rec']:04d}",
                "episode_id": f"{coh}:{rec}:r{run['run_ord_in_rec']:04d}",
                "episode_order": int(run["run_ord_in_rec"]),
                "onset_sec": t0,
                "offset_sec": t1,
                "af_onset": t0,
                "af_offset": t1,
                "landmark_sec": t0 + landmark_sec,
                "landmark_time": t0 + landmark_sec,
                "dur_sec": dur,
                "observed_duration": dur,
                "remaining_sec": rem_sec,
                "remaining_duration": rem_sec,
                "terminated": bool(terminated),
                "termination_event": int(terminated),
                "censoring_reason": cens_reason,
                "event_60m": bool(ev_H),
                "termination_within_60min": int(ev_H),
                "censored_before_60m": bool(cens_before_H),
                "resolved_60min_outcome": int(resolved_H),
                "historical_coverage": hist_cov,
                "historical_unknown_fraction": unk_frac,
                "w6h_unknown_sec": unk_s,
                "full_6h_preonset": bool(unk_s <= 1e-6),
                "w6h_burden": b_full if unk_frac <= 1e-6 else b_known,
                "historical_af_burden": b_full if unk_frac <= 1e-6 else b_known,
                "w6h_zero": float((b_full if unk_frac <= 1e-6 else b_known) <= 1e-12),
                "zero_burden_indicator": int((b_full if unk_frac <= 1e-6 else b_known) <= 1e-12),
                "w6h_density": d_strict,
                "historical_af_density": d_strict,
                "w6h_density_fill": float(d_strict) if np.isfinite(d_strict) else 0.0,
                "w6h_runs": int(n_runs_w),
                "historical_episode_count": int(n_runs_w),
                "w6h_log_runs": float(np.log1p(n_runs_w)),
                "w6h_recency_sec": rec_sec,
                "time_since_previous_af_termination": rec_sec,
                "w6h_log_recency": log_rec,
                "w6h_longest_share": long_share,
                "longest_episode_share": long_share,
                "w6h_longest_share_fill": float(long_share) if np.isfinite(long_share) else 0.0,
                "exact_last_af_dur_sec": last_dur,
                "previous_episode_duration": last_dur,
                "log_exact_last_dur": log_last_dur,
                "has_prior_af": has_prior,
                "previous_af_indicator": int(has_prior),
            }
            if compute_denom_bounds:
                b_unk_af = (af_s + unk_s) / lookback_sec
                af_plus_unk = merge_intervals(af_m + unk_ivs)
                rec_out["w6h_burden_full_window"] = b_full
                rec_out["w6h_burden_known_time"] = b_known
                rec_out["w6h_burden_unk_as_af"] = b_unk_af
                rec_out["w6h_density_unk_as_nonaf"] = d_strict
                rec_out["w6h_density_unk_as_af"] = exact_density(af_plus_unk, lookback_sec) if (0.0 < b_unk_af < 1.0) else np.nan
                rec_out["w6h_density_known_concat"] = compute_known_concat_density(g, w0, w1)
            rows.append(rec_out)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    return add_causal_f4_f5(df, landmark_sec=landmark_sec, horizon_sec=horizon_sec)


def add_causal_f4_f5(df: pd.DataFrame, landmark_sec: float = 360.0, horizon_sec: float = 3600.0) -> pd.DataFrame:
    df = df.sort_values(["cohort", "patient_id", "recording_id", "onset_sec"]).reset_index(drop=True)
    f_rows = []
    for _, g in df.groupby(["cohort", "patient_id"], sort=False):
        idxs = g.index.tolist()
        for pos, idx in enumerate(idxs):
            cur = g.loc[idx]
            cur_tL = float(cur["onset_sec"]) + landmark_sec
            cur_rec = cur["recording_id"]
            prior = g.iloc[:pos]
            prior_same = prior[prior["recording_id"] == cur_rec]

            n_term = 0
            n_nonterm = 0
            n_unres = 0
            mon_prior_sec = 0.0
            prior_dens = []

            for _, pr in prior_same.iterrows():
                p_tL = float(pr["onset_sec"]) + landmark_sec
                p_off = float(pr["offset_sec"])
                p_ev = bool(pr["event_60m"])
                p_cb = bool(pr["censored_before_60m"])
                mon_prior_sec += max(0.0, min(p_off, cur_tL) - float(pr["onset_sec"]))
                if p_ev and p_off <= cur_tL:
                    n_term += 1
                elif (not p_ev) and (not p_cb) and (p_tL + horizon_sec <= cur_tL):
                    n_nonterm += 1
                else:
                    n_unres += 1
                if pd.notna(pr["w6h_density"]):
                    prior_dens.append(float(pr["w6h_density"]))

            n_res = n_term + n_nonterm
            cur_d = float(cur["w6h_density"]) if pd.notna(cur["w6h_density"]) else np.nan
            run_mean_d = float(np.mean(prior_dens)) if prior_dens else np.nan
            delta_d = (cur_d - run_mean_d) if (np.isfinite(cur_d) and np.isfinite(run_mean_d)) else np.nan
            f_rows.append({
                "_idx": idx,
                "f4_n_prior_landmark_eps": int(len(prior_same)),
                "f4_n_prior_term_60m": int(n_term),
                "prior_60min_termination_count": int(n_term),
                "f4_n_prior_nonterm_60m": int(n_nonterm),
                "prior_60min_nontermination_count": int(n_nonterm),
                "f4_n_prior_unresolved_60m": int(n_unres),
                "f4_n_prior_resolved_60m": int(n_res),
                "prior_resolved_episode_count": int(n_res),
                "f4_raw_prior_term_rate_60m": float(n_term / n_res) if n_res > 0 else np.nan,
                "prior_observed_af_mon_sec": float(mon_prior_sec),
                "prior_estimated_termination_probability": np.nan,  # Populated exclusively from training partition EB prior
                "f5_running_mean_w6h_density": run_mean_d,
                "f5_delta_w6h_density_vs_running": delta_d,
                "f5_n_prior_def_density": int(len(prior_dens)),
            })
    f_df = pd.DataFrame(f_rows).set_index("_idx")
    out = pd.concat([df, f_df], axis=1)
    out["density_eligibility_category"] = np.where(
        out["w6h_burden"] <= 1e-12, "No_Historical_AF",
        np.where(out["w6h_burden"] >= 1.0 - 1e-12, "Continuous_Historical_AF",
                 np.where(out["w6h_runs"] == 1, "Defined_Density_SingleRun", "Defined_Density_MultiRun"))
    )
    return out


def verify_holter_parity(holter_rebuilt: pd.DataFrame):
    """Assert 100% parity between rebuilt Holter manifest and locked 3-cohort canonical manifest."""
    orig = pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet")
    assert len(holter_rebuilt) == len(orig), f"Holter episode count mismatch: {len(holter_rebuilt)} vs {len(orig)}"
    m = holter_rebuilt.merge(
        orig,
        left_on=["cohort", "patient", "record", "onset_sec"],
        right_on=["cohort", "patient", "record", "onset_sec"],
        suffixes=("_new", "_orig"),
    )
    assert len(m) == len(orig), f"Merge mismatch: {len(m)} vs {len(orig)}"
    for col in ["offset_sec", "remaining_sec", "w6h_burden", "w6h_density", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]:
        assert np.allclose(m[f"{col}_new"].values, m[f"{col}_orig"].values, atol=1e-5, equal_nan=True), f"Parity mismatch on {col}"
    assert np.array_equal(m["terminated_new"].astype(bool).values, m["terminated_orig"].astype(bool).values)
    assert np.array_equal(m["event_60m_new"].astype(bool).values, m["event_60m_orig"].astype(bool).values)
    print(f"Verified 100% Holter parity across all {len(orig)} episodes and 14 canonical columns.")


def export_blinded_adjudication_sample():
    """Create 40 blinded 15-s 500-Hz ECG PNG strips for independent EP adjudication (stored locally outside Git)."""
    rng = np.random.default_rng(20261215)
    mat_files = sorted(ZDIR.glob("*_ECG.mat"))
    pool = {"onset_0_to_1": [], "term_1_to_0": [], "clean_code0": [], "clean_code1": [], "long_rr_gap_gt10s": []}
    for fpath in mat_files:
        sid = fpath.name.split("_")[0]
        with h5py.File(fpath, "r") as f:
            n_ecg = int(max(f["ECG"].shape))
            qrs = np.asarray(f["QRSindex"][()], dtype=np.float64).ravel()
            rr = np.asarray(f["rr"][()], dtype=np.float64).ravel()
            ann = np.asarray(f["AF_annotation"][()], dtype=np.float64).ravel()
        onsets = np.where((ann[:-1] == 0.0) & (ann[1:] == 1.0))[0]
        for idx_t in onsets[:2]:
            if 15 <= idx_t < len(ann) - 15 and np.all(rr[idx_t - 10:idx_t + 10] < 3.0):
                pool["onset_0_to_1"].append((fpath, sid, float(qrs[idx_t + 1] / FS_Z), int(idx_t)))
        offs = np.where((ann[:-1] == 1.0) & (ann[1:] == 0.0))[0]
        for idx_t in offs[:2]:
            if 15 <= idx_t < len(ann) - 15 and np.all(rr[idx_t - 10:idx_t + 10] < 3.0):
                pool["term_1_to_0"].append((fpath, sid, float(qrs[idx_t + 1] / FS_Z), int(idx_t)))
        c0 = np.where((ann == 0.0) & (rr < 2.0))[0]
        if len(c0) > 200:
            idx_c = int(c0[len(c0) // 2])
            pool["clean_code0"].append((fpath, sid, float(qrs[idx_c] / FS_Z), idx_c))
        c1 = np.where((ann == 1.0) & (rr < 2.0))[0]
        if len(c1) > 200:
            idx_c = int(c1[len(c1) // 2])
            pool["clean_code1"].append((fpath, sid, float(qrs[idx_c] / FS_Z), idx_c))
        gaps = np.where(rr > 10.0)[0]
        if len(gaps) > 0:
            idx_g = int(gaps[0])
            pool["long_rr_gap_gt10s"].append((fpath, sid, float(qrs[idx_g] / FS_Z + rr[idx_g] * 0.5), idx_g))

    targets = [("onset_0_to_1", 10), ("term_1_to_0", 10), ("clean_code0", 8), ("clean_code1", 8), ("long_rr_gap_gt10s", 4)]
    selected = []
    for cat, k in targets:
        cands = pool[cat]
        chosen_idx = rng.choice(len(cands), size=min(k, len(cands)), replace=False)
        for j in chosen_idx:
            selected.append((cat, *cands[j]))

    perm = rng.permutation(len(selected))
    key_rows = []
    stratum_counts = {}
    for strip_num, orig_i in enumerate(perm, start=1):
        cat, fpath, sid, t_center, b_idx = selected[orig_i]
        stratum_counts[cat] = stratum_counts.get(cat, 0) + 1
        strip_id = f"BLIND_STRIP_{strip_num:02d}"
        with h5py.File(fpath, "r") as f:
            ds = f["ECG"]
            n_ecg = int(max(ds.shape))
            i0 = max(0, int((t_center - 7.5) * FS_Z))
            i1 = min(n_ecg, int((t_center + 7.5) * FS_Z))
            sig = np.asarray(ds[0, i0:i1] if ds.shape[0] == 1 else ds[i0:i1, 0], dtype=np.float64)
        fin = np.isfinite(sig)
        if fin.sum() >= 100:
            if not fin.all():
                idx_a = np.arange(len(sig))
                sig = np.interp(idx_a, idx_a[fin], sig[fin])
            sig = sosfiltfilt(SOS_BP, sig - np.median(sig))
        t_rel = np.arange(len(sig)) / FS_Z - 7.5
        fig, ax = plt.subplots(figsize=(8.0, 2.2))
        ax.plot(t_rel, sig, lw=0.7, color="#111111")
        ax.axvline(0.0, ls=":", color="#888888", lw=0.8)
        ax.set_xlim(-7.5, 7.5)
        ax.set_xlabel("Time (s, relative to strip center)")
        ax.set_ylabel("uV (0.5-40 Hz)")
        ax.set_title(f"{strip_id} (500 Hz single-lead ECG)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(BLIND_DIR / f"{strip_id}.png", dpi=200, facecolor="white")
        plt.close(fig)
        key_rows.append({"blind_strip_id": strip_id, "stratum": cat, "subject_id": sid, "t_center_sec": t_center, "beat_idx": b_idx})

    pd.DataFrame(key_rows).to_csv(LOCAL_OUT / "blinded_ecg_adjudication_key_PRIVATE.csv", index=False)
    sum_df = pd.DataFrame([{"stratum": k, "n_strips": v, "duration_sec": 15.0, "sampling_hz": 500} for k, v in sorted(stratum_counts.items())])
    sum_df.to_csv(MAN / "blinded_adjudication_sample_summary.csv", index=False)
    print(f"Exported {len(key_rows)} blinded ECG strips locally outside Git.")


def build_holter_harmonized_intervals(ri_holter: pd.DataFrame, rg0: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct exact continuous rhythm_intervals for Holter using beat-harmonized stage2/runs_g0 AF runs + stage1 unknown gaps."""
    out_rows = []
    rg0_grp = {k: v.sort_values("onset_sec") for k, v in rg0.groupby(["cohort", "patient", "record"], sort=False)}
    for (coh, pt, rec), g_raw in ri_holter.groupby(["cohort", "patient", "record"], sort=True):
        rec_start = float(g_raw["start_sec"].min())
        rec_end = float(g_raw["end_sec"].max())
        g_af = rg0_grp.get((coh, pt, rec))
        if g_af is not None and len(g_af) > 0 and bool(g_af.iloc[-1]["boundary_censored_end"]):
            rec_end = float(g_af.iloc[-1]["offset_sec"])
        # Collect AF intervals from runs_g0 and unknown intervals from rhythm_intervals
        events = []
        if g_af is not None:
            for _, r in g_af.iterrows():
                s, e = float(r["onset_sec"]), min(float(r["offset_sec"]), rec_end)
                if s < rec_end - 1e-9 and e > s + 1e-9:
                    events.append((s, e, "AF"))
        g_unk = g_raw[g_raw["rhythm"] == "unknown"]
        for _, r in g_unk.iterrows():
            s, e = float(r["start_sec"]), min(float(r["end_sec"]), rec_end)
            if s < rec_end - 1e-9 and e > s + 1e-9:
                events.append((s, e, "unknown"))
        # Build non-overlapping partition of [rec_start, rec_end] with AF taking priority over nonAF
        pts = sorted({rec_start, rec_end} | {x for s, e, _ in events for x in (s, e)})
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a <= 1e-9:
                continue
            mid = 0.5 * (a + b)
            lbl = "nonAF"
            for s, e, r_type in events:
                if s - 1e-9 <= mid <= e + 1e-9:
                    if r_type == "AF":
                        lbl = "AF"
                        break
                    lbl = "unknown"
            if out_rows and out_rows[-1]["cohort"] == coh and out_rows[-1]["patient"] == pt and out_rows[-1]["record"] == rec and out_rows[-1]["rhythm"] == lbl and abs(out_rows[-1]["end_sec"] - a) <= 1e-7:
                out_rows[-1]["end_sec"] = b
                out_rows[-1]["dur_sec"] = b - out_rows[-1]["start_sec"]
            else:
                out_rows.append({"cohort": coh, "patient": pt, "record": rec, "start_sec": a, "end_sec": b, "dur_sec": b - a, "rhythm": lbl})
    return pd.DataFrame(out_rows)


def main():
    # 1. Holter harmonized rhythm intervals & parity verification
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    holter_man = extract_episodes_from_intervals(ri_holter, lookback_sec=21600.0, landmark_sec=360.0, horizon_sec=3600.0, max_unk_frac=0.0)
    verify_holter_parity(holter_man)

    # 2. Zenodo manifests (strict, relaxed <=5% with denominator bounds, gap 5s & 30s, gap30s bridged)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    ri_z5 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap5s.parquet").assign(cohort="ZENODO")
    ri_z30 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap30s.parquet").assign(cohort="ZENODO")

    zen_strict_10 = extract_episodes_from_intervals(ri_z10, 21600.0, 360.0, 3600.0, max_unk_frac=0.0, compute_denom_bounds=True)
    zen_tol5_10 = extract_episodes_from_intervals(ri_z10, 21600.0, 360.0, 3600.0, max_unk_frac=0.05, compute_denom_bounds=True)
    zen_tol1_10 = extract_episodes_from_intervals(ri_z10, 21600.0, 360.0, 3600.0, max_unk_frac=0.01, compute_denom_bounds=True)
    zen_strict_5 = extract_episodes_from_intervals(ri_z5, 21600.0, 360.0, 3600.0, max_unk_frac=0.0, compute_denom_bounds=True)
    zen_strict_30 = extract_episodes_from_intervals(ri_z30, 21600.0, 360.0, 3600.0, max_unk_frac=0.0, compute_denom_bounds=True)
    zen_bridged_30 = extract_episodes_from_intervals(ri_z10, 21600.0, 360.0, 3600.0, max_unk_frac=0.0, bridge_gap_sec=30.0)

    assert len(zen_strict_10) == 116 and zen_strict_10["patient_id"].nunique() == 16
    assert int(zen_strict_10["w6h_density"].notna().sum()) == 101
    assert int(zen_strict_10.loc[zen_strict_10["w6h_density"].notna(), "patient_id"].nunique()) == 11
    assert int(zen_strict_10["event_60m"].sum()) == 84
    assert int((zen_strict_10["f4_n_prior_resolved_60m"] > 5).sum()) == 63
    assert len(zen_tol5_10) == 175 and zen_tol5_10["patient_id"].nunique() == 20
    assert int(zen_tol5_10["w6h_density"].notna().sum()) == 149

    four_strict = pd.concat([holter_man, zen_strict_10], ignore_index=True)
    four_tol5 = pd.concat([holter_man, zen_tol5_10], ignore_index=True)
    assert len(four_strict) == 734 and four_strict["patient_id"].nunique() == 217

    holter_man.to_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet", index=False)
    zen_strict_10.to_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet", index=False)
    zen_tol5_10.to_parquet(LOCAL_OUT / "manifest_zenodo_tol5pct_gap10s.parquet", index=False)
    zen_tol1_10.to_parquet(LOCAL_OUT / "manifest_zenodo_tol1pct_gap10s.parquet", index=False)
    zen_strict_5.to_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap5s.parquet", index=False)
    zen_strict_30.to_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap30s.parquet", index=False)
    zen_bridged_30.to_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s_bridged30s.parquet", index=False)
    four_strict.to_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet", index=False)
    four_tol5.to_parquet(LOCAL_OUT / "manifest_four_cohort_tol5pct_gap10s.parquet", index=False)

    # 3. Precompute Stage VI Temporal Manifests (Lookbacks 1h-72h, Landmarks 2m-60m, Horizons 5m-24h)
    ri_four = pd.concat([ri_holter[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]], ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)
    lb_dir = LOCAL_OUT / "temporal_manifests"
    lb_dir.mkdir(exist_ok=True)
    for lb_h in [1, 2, 3, 6, 12, 24, 48, 72]:
        m_lb = extract_episodes_from_intervals(ri_four, lookback_sec=lb_h * 3600.0, landmark_sec=360.0, horizon_sec=3600.0, max_unk_frac=0.0)
        m_lb.to_parquet(lb_dir / f"lookback_{lb_h}h.parquet", index=False)
    for lm_m in [2, 5, 6, 10, 15, 30, 60]:
        m_lm = extract_episodes_from_intervals(ri_four, lookback_sec=21600.0, landmark_sec=lm_m * 60.0, horizon_sec=3600.0, max_unk_frac=0.0)
        m_lm.to_parquet(lb_dir / f"landmark_{lm_m}m.parquet", index=False)
    for h_lbl, h_sec in [("5m", 300.0), ("15m", 900.0), ("30m", 1800.0), ("60m", 3600.0), ("2h", 7200.0), ("4h", 14400.0), ("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0)]:
        m_hz = extract_episodes_from_intervals(ri_four, lookback_sec=21600.0, landmark_sec=360.0, horizon_sec=h_sec, max_unk_frac=0.0)
        m_hz.to_parquet(lb_dir / f"horizon_{h_lbl}.parquet", index=False)

    # 4. Cohort inventory & eligibility cascade CSVs (aggregate only)
    inv_rows = []
    for coh in ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]:
        rc = ri_four[ri_four["cohort"] == coh]
        mc = four_strict[four_strict["cohort"] == coh]
        dc = mc[mc["w6h_density"].notna()]
        inv_rows.append({
            "cohort": coh,
            "n_recordings": int(rc["record"].nunique()),
            "n_patients_total": int(rc["patient"].nunique()),
            "total_monitoring_hours": float(rc["dur_sec"].sum() / 3600.0),
            "known_rhythm_hours": float(rc.loc[rc["rhythm"] != "unknown", "dur_sec"].sum() / 3600.0),
            "af_rhythm_hours": float(rc.loc[rc["rhythm"] == "AF", "dur_sec"].sum() / 3600.0),
            "n_raw_af_intervals": int((rc["rhythm"] == "AF").sum()),
            "n_landmark_6m_episodes": int(len(mc)),
            "n_landmark_6m_patients": int(mc["patient_id"].nunique()),
            "n_defined_6h_density_episodes": int(len(dc)),
            "n_defined_6h_density_patients": int(dc["patient_id"].nunique()),
            "n_events_60m": int(mc["event_60m"].sum()),
            "n_terminated_followup": int(mc["terminated"].sum()),
            "n_censored_before_60m": int(mc["censored_before_60m"].sum()),
            "n_gt5_prior_resolved": int((mc["f4_n_prior_resolved_60m"] > 5).sum()),
        })
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(RES / "cohort_inventory.csv", index=False)

    # Eligibility cascade (per cohort)
    cas_rows = []
    for coh in ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]:
        rc = ri_four[ri_four["cohort"] == coh]
        mc = four_strict[four_strict["cohort"] == coh]
        raw_runs_c = int((rc["rhythm"] == "AF").sum())
        cas_rows.extend([
            {"cohort": coh, "stage": "1_Total_Monitored_Patients", "n_episodes": np.nan, "n_patients": int(rc["patient"].nunique())},
            {"cohort": coh, "stage": "2_Raw_AF_Segments_or_Runs", "n_episodes": raw_runs_c, "n_patients": int(rc.loc[rc["rhythm"] == "AF", "patient"].nunique())},
            {"cohort": coh, "stage": "3_Strict_6m_Landmark_6h_Known", "n_episodes": int(len(mc)), "n_patients": int(mc["patient_id"].nunique())},
            {"cohort": coh, "stage": "4_Strict_Defined_6h_Density", "n_episodes": int(mc["w6h_density"].notna().sum()), "n_patients": int(mc.loc[mc["w6h_density"].notna(), "patient_id"].nunique())},
            {"cohort": coh, "stage": "5_Observed_60m_Terminations", "n_episodes": int(mc["event_60m"].sum()), "n_patients": int(mc.loc[mc["event_60m"], "patient_id"].nunique())},
        ])
    pd.DataFrame(cas_rows).to_csv(RES / "eligibility_cascade.csv", index=False)

    # 5. Export 40-strip blinded adjudication sample (skip if already generated)
    if len(list(BLIND_DIR.glob("BLIND_STRIP_*.png"))) != 40 or not (MAN / "blinded_adjudication_sample_summary.csv").exists():
        export_blinded_adjudication_sample()
    else:
        print("Blinded 40 ECG strips already present; skipping re-plot.")

    print("=== FOUR-COHORT INVENTORY ===")
    print(inv_df.to_string(index=False))


if __name__ == "__main__":
    main()
