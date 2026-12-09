#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 14: Electrophysiological feature validity audit, multiplicity correction, and residual plots."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import wfdb

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "experiments" / "entrench_af" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S3 = _load_mod("stage3_mod", SCRIPTS_DIR / "03_sqi_calibration.py")
S5 = _load_mod("stage5_mod", SCRIPTS_DIR / "05_markers_terminal_af.py")


def main() -> None:
    ep_df = pd.read_parquet(V1_DIR / "electrophysiological_episodes.parquet").reset_index(drop=True)
    sub = ep_df[(ep_df["sqi_pass"]) & (ep_df["status"] == "defined")].copy().reset_index(drop=True)
    sub["density_10"] = sub["density"] * 10.0
    sub["burden_10"] = sub["burden"] * 10.0

    # 1. Inspect WFDB header metadata (lead names, units, fs) for representative records
    lta_rec = wfdb.rdheader("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference/00")
    shdb_rec = wfdb.rdheader("/data/mithunmanivannan/datasets/shdb_af/001")
    meta_rows = [
        dict(
            row_type="recording_system_metadata", cohort="LTAFDB",
            fs_hz=float(lta_rec.fs), lead_0=str(lta_rec.sig_name[0]), units=str(lta_rec.units[0]),
            n_sqi_pass=int((sub["cohort"] == "LTAFDB").sum()),
            fwave_env_median_mv=float(sub.loc[sub["cohort"] == "LTAFDB", "fwave_env_mv"].median()),
            fwave_env_iqr_mv=float(sub.loc[sub["cohort"] == "LTAFDB", "fwave_env_mv"].quantile(0.75) - sub.loc[sub["cohort"] == "LTAFDB", "fwave_env_mv"].quantile(0.25)),
            afr_plausible_4_10hz_pct=float(((sub.loc[sub["cohort"] == "LTAFDB", "afr_hz"] >= 4.0) & (sub.loc[sub["cohort"] == "LTAFDB", "afr_hz"] <= 10.0)).mean() * 100.0),
        ),
        dict(
            row_type="recording_system_metadata", cohort="SHDB",
            fs_hz=float(shdb_rec.fs), lead_0=str(shdb_rec.sig_name[0]), units=str(shdb_rec.units[0]),
            n_sqi_pass=int((sub["cohort"] == "SHDB").sum()),
            fwave_env_median_mv=float(sub.loc[sub["cohort"] == "SHDB", "fwave_env_mv"].median()),
            fwave_env_iqr_mv=float(sub.loc[sub["cohort"] == "SHDB", "fwave_env_mv"].quantile(0.75) - sub.loc[sub["cohort"] == "SHDB", "fwave_env_mv"].quantile(0.25)),
            afr_plausible_4_10hz_pct=float(((sub.loc[sub["cohort"] == "SHDB", "afr_hz"] >= 4.0) & (sub.loc[sub["cohort"] == "SHDB", "afr_hz"] <= 10.0)).mean() * 100.0),
        ),
        dict(
            row_type="recording_system_metadata", cohort="IRIDIA",
            fs_hz=200.0, lead_0="HDF5_ch0_Holter", units="mV_native",
            n_sqi_pass=int((sub["cohort"] == "IRIDIA").sum()),
            fwave_env_median_mv=float(sub.loc[sub["cohort"] == "IRIDIA", "fwave_env_mv"].median()),
            fwave_env_iqr_mv=float(sub.loc[sub["cohort"] == "IRIDIA", "fwave_env_mv"].quantile(0.75) - sub.loc[sub["cohort"] == "IRIDIA", "fwave_env_mv"].quantile(0.25)),
            afr_plausible_4_10hz_pct=float(((sub.loc[sub["cohort"] == "IRIDIA", "afr_hz"] >= 4.0) & (sub.loc[sub["cohort"] == "IRIDIA", "afr_hz"] <= 10.0)).mean() * 100.0),
        ),
    ]

    # 2. Multiplicity-corrected pooled & within-cohort tests across all 9 EP features
    ep_features = [
        "afr_hz", "org_index", "spec_decay", "fwave_env_mv", "fwave_sampen",
        "vent_rate_bpm", "median_rr_ms", "rr_iqr_over_med", "rr_sampen",
    ]
    coh_d = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
    X_all = sm.add_constant(pd.concat([sub[["density_10", "burden_10"]], coh_d], axis=1))
    pooled_tests = []
    for feat in ep_features:
        v = sub[feat].notna()
        mod = sm.OLS(sub.loc[v, feat].astype(float), X_all.loc[v]).fit(
            cov_type="cluster", cov_kwds={"groups": sub.loc[v, "patient"]}
        )
        pooled_tests.append(dict(
            row_type="pooled_ep_vs_density_multiplicity", cohort="ALL", feature=feat,
            n_episodes=int(v.sum()), n_patients=int(sub.loc[v, "patient"].nunique()),
            beta_per_010_density=float(mod.params["density_10"]),
            se_clustered=float(mod.bse["density_10"]),
            p_raw=float(mod.pvalues["density_10"]),
        ))
    p_raws = [r["p_raw"] for r in pooled_tests]
    _, p_holm, _, _ = multipletests(p_raws, method="holm")
    _, p_bonf, _, _ = multipletests(p_raws, method="bonferroni")
    for r, ph, pb in zip(pooled_tests, p_holm, p_bonf):
        r["p_holm"] = float(ph)
        r["p_bonferroni"] = float(pb)
        r["survives_bonf_005"] = bool(pb < 0.05)

    # Within-cohort tests for key EP features (afr_hz, fwave_env_mv, rr_iqr_over_med)
    within_coh_rows = []
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        csub = sub[sub["cohort"] == coh].copy().reset_index(drop=True)
        Xc = sm.add_constant(csub[["density_10", "burden_10"]])
        for feat in ["afr_hz", "fwave_env_mv", "rr_iqr_over_med"]:
            v = csub[feat].notna()
            if v.sum() < 15:
                continue
            mod = sm.OLS(csub.loc[v, feat].astype(float), Xc.loc[v]).fit(
                cov_type="cluster", cov_kwds={"groups": csub.loc[v, "patient"]}
            )
            within_coh_rows.append(dict(
                row_type="within_cohort_ep_vs_density", cohort=coh, feature=feat,
                n_episodes=int(v.sum()), n_patients=int(csub.loc[v, "patient"].nunique()),
                beta_per_010_density=float(mod.params["density_10"]),
                se_clustered=float(mod.bse["density_10"]),
                p_raw=float(mod.pvalues["density_10"]),
            ))

    # 3. QRST cancellation quality audit & blinded residual plots (1 representative per cohort)
    qrst_rows = []
    for k_idx, coh in enumerate(["IRIDIA", "SHDB", "LTAFDB"], start=1):
        row = sub[sub["cohort"] == coh].iloc[0]
        reader = S5.RecordReader(coh, str(row["record"]))
        fs = reader.fs
        seg = reader.read_segment(float(row["onset_sec"]), float(row["onset_sec"]) + 300.0)
        bsqi, q_xq = S3.compute_bsqi(seg, fs)
        qrs = q_xq if len(q_xq) >= 10 else S3.detect_qrs_energy(seg, fs)
        filt = S3.bandpass_filter_ecg(seg, fs)
        res, _ = S3.adaptive_median_qrst_cancellation(filt, qrs, fs)

        # Residual ventricular contamination metric: RMS ratio inside +/-40ms of R-peaks vs outside
        win_samp = int(round(0.04 * fs))
        qrs_mask = np.zeros(len(res), dtype=bool)
        for q in qrs:
            qrs_mask[max(0, int(q) - win_samp): min(len(res), int(q) + win_samp)] = True
        rms_filt = float(np.sqrt(np.mean(filt ** 2)))
        rms_res = float(np.sqrt(np.mean(res ** 2)))
        qrs_atten_db = float(20.0 * np.log10(max(rms_filt, 1e-9) / max(rms_res, 1e-9)))
        res_qrs_vs_tq = float(np.sqrt(np.mean(res[qrs_mask] ** 2)) / max(np.sqrt(np.mean(res[~qrs_mask] ** 2)), 1e-9))

        qrst_rows.append(dict(
            row_type="qrst_cancellation_audit", cohort=coh, feature=f"EP_SAMPLE_{k_idx}",
            fs_hz=float(fs), bsqi=float(bsqi), qrs_attenuation_db=qrs_atten_db,
            residual_qrs_to_tq_rms_ratio=res_qrs_vs_tq,
        ))

        # Plot 10s strip + 3-12 Hz PSD (blinded)
        fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.0), constrained_layout=True)
        t_s = np.arange(int(10 * fs)) / fs
        axes[0].plot(t_s, filt[:len(t_s)], color="#1a365d", lw=1.0)
        q_in = qrs[qrs < len(t_s)]
        axes[0].scatter(q_in / fs, filt[q_in], color="#e53e3e", s=22, zorder=5, label="QRS")
        axes[0].set_title(f"Blinded Sample {k_idx}: Bandpass ECG (10 s) | bSQI={bsqi:.3f}")
        axes[0].set_ylabel("mV")
        axes[0].legend(frameon=False, loc="upper right")

        axes[1].plot(t_s, res[:len(t_s)], color="#2f855a", lw=1.0)
        axes[1].set_title(f"QRST-Cancelled Atrial Residual | Attenuation={qrs_atten_db:.1f} dB, QRS/TQ ratio={res_qrs_vs_tq:.2f}")
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("mV")

        nperseg = min(len(res), int(fs * 8))
        freqs, psd = signal.welch(res, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
        band = (freqs >= 3.0) & (freqs <= 12.0)
        axes[2].plot(freqs[band], psd[band], color="#805ad5", lw=1.5)
        axes[2].axvline(float(row["afr_hz"]), color="#c53030", ls="--", lw=1.2, label=f"AFR={row['afr_hz']:.2f} Hz")
        axes[2].set_title("Atrial Residual Welch PSD (3–12 Hz)")
        axes[2].set_xlabel("Frequency (Hz)")
        axes[2].set_ylabel("PSD")
        axes[2].legend(frameon=False)

        fig.savefig(V2_DIR / "ep_residual_strips" / f"EP_SAMPLE_{k_idx}.png", dpi=200)
        plt.close(fig)

    out_df = pd.DataFrame(meta_rows + pooled_tests + within_coh_rows + qrst_rows)
    out_df.to_csv(V2_DIR / "ep_feature_validity.csv", index=False)

    print("=== Experiment 14: EP Feature Validity & Multiplicity ===")
    print("\nRecording System & Voltage Comparability:")
    print(pd.DataFrame(meta_rows)[["cohort", "fs_hz", "lead_0", "units", "n_sqi_pass", "fwave_env_median_mv", "fwave_env_iqr_mv", "afr_plausible_4_10hz_pct"]].to_string(index=False))
    print("\nPooled EP vs Density (Holm/Bonferroni across 9 tests):")
    print(pd.DataFrame(pooled_tests)[["feature", "n_episodes", "beta_per_010_density", "p_raw", "p_holm", "p_bonferroni", "survives_bonf_005"]].to_string(index=False))
    print("\nWithin-Cohort EP vs Density:")
    print(pd.DataFrame(within_coh_rows)[["cohort", "feature", "n_episodes", "beta_per_010_density", "p_raw"]].to_string(index=False))


if __name__ == "__main__":
    main()
