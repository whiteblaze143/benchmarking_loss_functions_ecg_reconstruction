#!/usr/bin/env python3
"""Experiment 5: Quality-gated ECG electrophysiology from first 5 min (0-300s) before 6-min landmark."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import signal
import statsmodels.api as sm

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "experiments" / "entrench_af" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S3 = _load_mod("stage3_mod", SCRIPTS_DIR / "03_sqi_calibration.py")
S5 = _load_mod("stage5_mod", SCRIPTS_DIR / "05_markers_terminal_af.py")


def compute_atrial_spectral_and_envelope(ecg: np.ndarray, qrs: np.ndarray, fs: float) -> dict:
    """Compute AFR, Organization Index (OI), spectral exponential decay, and f-wave envelope amplitude."""
    if len(qrs) < 10 or len(ecg) < int(fs * 10):
        return dict(afr_hz=np.nan, org_index=np.nan, spec_decay=np.nan, fwave_env_mv=np.nan, fwave_sampen=np.nan)
    try:
        filt = S3.bandpass_filter_ecg(ecg, fs)
        res, _ = S3.adaptive_median_qrst_cancellation(filt, qrs, fs)
        # Welch PSD on atrial residual
        nperseg = min(len(res), int(fs * 8))
        freqs, psd = signal.welch(res, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
        band = (freqs >= 3.0) & (freqs <= 12.0)
        if not np.any(band) or np.sum(psd[band]) <= 1e-12:
            return dict(afr_hz=np.nan, org_index=np.nan, spec_decay=np.nan, fwave_env_mv=np.nan, fwave_sampen=np.nan)
        f_b = freqs[band]
        p_b = psd[band]
        peak_idx = int(np.argmax(p_b))
        afr_hz = float(f_b[peak_idx])
        # Organization index: power within +/- 0.5 Hz of AFR (plus 2*AFR harmonic if <=12 Hz) / total 3-12 Hz power
        near_f1 = np.abs(f_b - afr_hz) <= 0.5
        near_f2 = np.abs(f_b - 2.0 * afr_hz) <= 0.5
        org_index = float(np.sum(p_b[near_f1 | near_f2]) / np.sum(p_b))
        # Spectral exponential decay: negative slope of log(PSD) vs frequency over [afr_hz, 12 Hz]
        hi_mask = (f_b >= afr_hz) & (p_b > 0)
        if np.sum(hi_mask) >= 4:
            slope = float(np.polyfit(f_b[hi_mask], np.log(p_b[hi_mask]), 1)[0])
            spec_decay = -slope
        else:
            spec_decay = np.nan
        # F-wave envelope amplitude (RMS / median Hilbert envelope of 2.5-12 Hz atrial residual)
        nyq = 0.5 * fs
        b, a = signal.butter(3, [2.5 / nyq, min(12.0 / nyq, 0.99)], btype="band")
        aa = signal.filtfilt(b, a, res)
        env = np.abs(signal.hilbert(aa))
        fwave_env_mv = float(np.median(env))
        decim = max(1, int(round(fs / 50.0)))
        fw_se = float(S3.sample_entropy(aa[::decim], m=2, r_factor=0.2, max_len=1000))
        return dict(
            afr_hz=afr_hz,
            org_index=org_index,
            spec_decay=spec_decay,
            fwave_env_mv=fwave_env_mv,
            fwave_sampen=fw_se,
        )
    except Exception:
        return dict(afr_hz=np.nan, org_index=np.nan, spec_decay=np.nan, fwave_env_mv=np.nan, fwave_sampen=np.nan)


def process_record_group(args):
    cohort, record_id, ep_list = args
    reader = S5.RecordReader(cohort, record_id)
    fs = reader.fs
    out = []
    for ep in ep_list:
        t_on = float(ep["onset_sec"])
        # First 5 minutes (0-300s) strictly before 6-min (360s) landmark
        seg = reader.read_segment(t_on, t_on + 300.0)
        if seg is None or len(seg) < int(fs * 30) or not np.all(np.isfinite(seg)):
            out.append(dict(run_id=ep["run_id"], sqi_bsqi=np.nan, sqi_pass=False, n_qrs=0))
            continue
        bsqi, q_xq = S3.compute_bsqi(seg, fs)
        bsqi = float(bsqi)
        qrs = q_xq if len(q_xq) >= 10 else S3.detect_qrs_energy(seg, fs)

        rr_s = np.diff(qrs) / fs * 1000.0 if len(qrs) >= 2 else np.array([])
        valid_rr = rr_s[(rr_s >= 250.0) & (rr_s <= 2500.0)]
        if len(valid_rr) >= 20:
            med_rr = float(np.median(valid_rr))
            vent_rate = float(60000.0 / med_rr)
            rr_iqr_med = float((np.percentile(valid_rr, 75) - np.percentile(valid_rr, 25)) / med_rr)
            rr_m = S3.compute_rr_markers(qrs, fs)
        else:
            med_rr = vent_rate = rr_iqr_med = np.nan
            rr_m = {"VCC": np.nan, "RR_SampEn": np.nan, "RMSSD": np.nan}

        atrial = compute_atrial_spectral_and_envelope(seg, qrs, fs)
        sqi_pass = bool(
            np.isfinite(bsqi)
            and bsqi >= 0.80
            and len(valid_rr) >= 100
            and np.isfinite(atrial["afr_hz"])
            and (3.0 <= atrial["afr_hz"] <= 12.0)
        )
        rec = dict(
            run_id=ep["run_id"],
            sqi_bsqi=bsqi,
            sqi_pass=sqi_pass,
            n_qrs=int(len(qrs)),
            median_rr_ms=med_rr,
            vent_rate_bpm=vent_rate,
            rr_iqr_over_med=rr_iqr_med,
            rr_rmssd_ms=rr_m["RMSSD"],
            rr_sampen=rr_m["RR_SampEn"],
        )
        rec.update(atrial)
        out.append(rec)
    return out


def main() -> None:
    lm = pd.read_csv(OUT_DIR / "density_af_landmark_manifest.csv")
    df6 = lm[lm["landmark_min"] == 6].copy().reset_index(drop=True)

    # Group by (cohort, record) for parallel extraction
    tasks = []
    for (coh, rec), g in df6.groupby(["cohort", "record"]):
        ep_list = g[["run_id", "onset_sec"]].to_dict("records")
        tasks.append((coh, rec, ep_list))

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process_record_group, t) for t in tasks]
        for f in as_completed(futs):
            rows.extend(f.result())

    ep_phys = pd.DataFrame(rows)
    merged = df6.merge(ep_phys, on="run_id", how="left")
    merged.to_parquet(OUT_DIR / "electrophysiological_episodes.parquet", index=False)

    # Quality-gating summary by cohort
    qc_sum = merged.groupby("cohort").agg(
        total_episodes=("run_id", "size"),
        sqi_pass_n=("sqi_pass", "sum"),
        sqi_pass_rate=("sqi_pass", "mean"),
        median_bsqi=("sqi_bsqi", "median"),
    ).reset_index()

    # Statistical tests on SQI-passing episodes with defined 6h density
    sub = merged[(merged["sqi_pass"]) & (merged["status"] == "defined")].copy().reset_index(drop=True)
    sub["density_10"] = sub["density"] * 10.0
    sub["burden_10"] = sub["burden"] * 10.0

    ep_features = [
        "afr_hz",
        "org_index",
        "spec_decay",
        "fwave_env_mv",
        "fwave_sampen",
        "vent_rate_bpm",
        "median_rr_ms",
        "rr_iqr_over_med",
        "rr_sampen",
    ]

    analysis_rows = []
    for _, r in qc_sum.iterrows():
        analysis_rows.append(
            dict(
                row_type="quality_gate_summary",
                cohort=r["cohort"],
                n_episodes=int(r["total_episodes"]),
                sqi_pass_n=int(r["sqi_pass_n"]),
                sqi_pass_rate=float(r["sqi_pass_rate"]),
                median_bsqi=float(r["median_bsqi"]),
            )
        )

    # 1. Regression of EP feature on density_10 + burden_10 + cohort (patient-clustered SE)
    coh_dummies = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
    X_reg = sm.add_constant(pd.concat([sub[["density_10", "burden_10"]], coh_dummies], axis=1))
    for feat in ep_features:
        valid = sub[feat].notna()
        if valid.sum() < 30:
            continue
        mod = sm.OLS(sub.loc[valid, feat].astype(float), X_reg.loc[valid]).fit(
            cov_type="cluster", cov_kwds={"groups": sub.loc[valid, "patient"]}
        )
        beta = float(mod.params["density_10"])
        se = float(mod.bse["density_10"])
        pval = float(mod.pvalues["density_10"])
        analysis_rows.append(
            dict(
                row_type="ep_feature_vs_density_adj_burden",
                feature=feat,
                n_episodes=int(valid.sum()),
                n_patients=int(sub.loc[valid, "patient"].nunique()),
                beta_per_010_density=beta,
                se_clustered=se,
                p_value=pval,
                mean_val=float(sub.loc[valid, feat].mean()),
                sd_val=float(sub.loc[valid, feat].std()),
            )
        )

    # 2. Cox termination models: Baseline (burden + density) vs + EP features
    cox_base_cols = ["burden_10", "density_10"]
    cox_ep_cols = ["afr_hz", "org_index", "fwave_env_mv", "vent_rate_bpm", "rr_iqr_over_med"]
    work = sub[["remaining_sec", "terminated", "patient", "cohort"] + cox_base_cols + cox_ep_cols].dropna().reset_index(drop=True)
    if len(work) >= 30:
        cph_b = CoxPHFitter(penalizer=1e-3)
        cph_b.fit(work[["remaining_sec", "terminated", "patient", "cohort"] + cox_base_cols],
                  duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True)
        cph_e = CoxPHFitter(penalizer=1e-3)
        cph_e.fit(work, duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True)

        for m_label, cph_obj in [("Cox_Burden_Density_SQIPass", cph_b), ("Cox_Burden_Density_Plus_EP", cph_e)]:
            hr = float(np.exp(cph_obj.params_["density_10"]))
            ci = cph_obj.confidence_intervals_.loc["density_10"]
            analysis_rows.append(
                dict(
                    row_type="cox_ep_attenuation",
                    feature=m_label,
                    n_episodes=len(work),
                    n_patients=int(work["patient"].nunique()),
                    density_hr_per_010=hr,
                    ci_low=float(np.exp(ci.iloc[0])),
                    ci_high=float(np.exp(ci.iloc[1])),
                    p_value=float(cph_obj.summary.loc["density_10", "p"]),
                    cox_loglik=float(cph_obj.log_likelihood_),
                )
            )
        # Also record individual EP HRs in the joint model
        for ef in cox_ep_cols:
            hr = float(np.exp(cph_e.params_[ef]))
            ci = cph_e.confidence_intervals_.loc[ef]
            analysis_rows.append(
                dict(
                    row_type="cox_ep_predictor_hr",
                    feature=ef,
                    n_episodes=len(work),
                    n_patients=int(work["patient"].nunique()),
                    density_hr_per_010=hr,
                    ci_low=float(np.exp(ci.iloc[0])),
                    ci_high=float(np.exp(ci.iloc[1])),
                    p_value=float(cph_e.summary.loc[ef, "p"]),
                )
            )

    res_df = pd.DataFrame(analysis_rows)
    res_df.to_csv(OUT_DIR / "electrophysiological_feature_analysis.csv", index=False)

    print("=== Experiment 5: Quality-Gated ECG Electrophysiology ===")
    print("\nSQI Quality Gate Summary:")
    print(qc_sum.to_string(index=False))
    print("\nEP Features vs Pre-Onset Density (adjusted for burden & cohort, clustered SE):")
    print(res_df[res_df["row_type"] == "ep_feature_vs_density_adj_burden"][["feature", "n_episodes", "n_patients", "beta_per_010_density", "se_clustered", "p_value"]].to_string(index=False))
    print("\nCox Termination Attenuation & EP Predictors:")
    print(res_df[res_df["row_type"].isin(["cox_ep_attenuation", "cox_ep_predictor_hr"])][["row_type", "feature", "n_episodes", "density_hr_per_010", "ci_low", "ci_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
