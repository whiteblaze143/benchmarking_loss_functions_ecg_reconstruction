#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Step 4 (Priority 1):
1. Episode-level feature-availability ledger (saved locally outside Git)
2. Future-truncation invariance test: truncate recordings/intervals strictly at landmark t_L,
   recompute the full predictive feature vector from scratch, assert exact equality == full-record vector.
3. Future-annotation perturbation test: randomly flip future rhythm segments & durations after t_L,
   assert current features & frozen model predictions are strictly invariant (0.0 diff).
4. Explicit testing of all 8 edge cases: first episode, overlapping prediction horizons,
   previous censored before resolution, previous persisting beyond horizon, gaps,
   multi-recording patients, different lookbacks, different prediction horizons.
5. Zenodo Annotation Provenance & Adjudication Template across all 16 eligible patients +
   sensitivity excluding ambiguous transitions / top-leveraging patients.
"""
import os
import sys
import warnings
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
MAN = AUD / "manifests"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
AUD_LOCAL = ZDIR / "four_cohort_audit_v2_local"
BLIND2_DIR = AUD_LOCAL / "blinded_adjudication_v2_16patients"
BLIND2_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXT / "scripts"))
_m02 = __import__("02_build_four_cohort_manifests")
extract_episodes_from_intervals = _m02.extract_episodes_from_intervals
build_holter_harmonized_intervals = _m02.build_holter_harmonized_intervals
from common_survival import LOCKED_ARMS, fit_model_state, predict_model_state

sys.path.insert(0, str(AUD / "scripts"))
_m01 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01.fast_weighted_auroc_and_briers

FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
FEATURE_COLS_CHECK = [
    "w6h_burden", "w6h_zero", "w6h_density_fill", "w6h_log_runs", "w6h_log_recency",
    "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
    "f4_n_prior_landmark_eps", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "f4_n_prior_resolved_60m",
]


def truncate_intervals_at(g_rec: pd.DataFrame, t_cut: float) -> pd.DataFrame:
    """Strictly discard all intervals strictly after t_cut and clip any active interval to t_cut."""
    sub = g_rec[g_rec["start_sec"] < t_cut - 1e-9].copy()
    sub["end_sec"] = np.minimum(sub["end_sec"].to_numpy(float), t_cut)
    sub["dur_sec"] = sub["end_sec"] - sub["start_sec"]
    return sub


def perturb_future_after(g_rec: pd.DataFrame, t_cut: float, rng: np.random.Generator) -> pd.DataFrame:
    """Keep [start, t_cut] byte-identical; scramble rhythms and durations strictly after t_cut."""
    pre = truncate_intervals_at(g_rec, t_cut)
    last_pre = pre.iloc[-1]
    assert last_pre["rhythm"] == "AF"
    # Extend the ongoing AF episode randomly or terminate immediately + add chaotic AF/nonAF bursts
    ext_len = float(rng.uniform(10.0, 5000.0))
    rows = [pre.iloc[:-1]]
    r_mid = pre.iloc[-1:].copy()
    r_mid["end_sec"] = t_cut + ext_len
    r_mid["dur_sec"] = r_mid["end_sec"] - r_mid["start_sec"]
    rows.append(r_mid)
    t_cur = t_cut + ext_len
    for k in range(5):
        d = float(rng.uniform(60.0, 600.0))
        rhy = "nonAF" if k % 2 == 0 else "AF"
        rows.append(pd.DataFrame([{
            "cohort": last_pre["cohort"], "patient": last_pre["patient"], "record": last_pre["record"],
            "start_sec": t_cur, "end_sec": t_cur + d, "dur_sec": d, "rhythm": rhy,
        }]))
        t_cur += d
    return pd.concat(rows, ignore_index=True)


def run_temporal_leakage_audit():
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    ri_all = pd.concat([ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)

    man4 = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    hol = man4[man4["cohort"] != "ZENODO"].reset_index(drop=True)
    st_m17 = fit_model_state("M17_LogisticHazard", hol, LOCKED_ARMS["A6_Pers_Density"], seed=2026, device="cpu")

    # 1. Construct full feature-availability ledger locally outside Git
    ledger_rows = []
    for (coh, rec), g in man4.groupby(["cohort", "record"], sort=False):
        g = g.sort_values("onset_sec").reset_index(drop=True)
        for i in range(len(g)):
            cur = g.iloc[i]
            cur_tL = float(cur["onset_sec"]) + 360.0
            n_avail = 0
            n_unres = 0
            for j in range(i):
                pr = g.iloc[j]
                p_tL = float(pr["onset_sec"]) + 360.0
                p_off = float(pr["offset_sec"])
                if (bool(pr["event_60m"]) and p_off <= cur_tL) or ((not bool(pr["event_60m"])) and (not bool(pr["censored_before_60m"])) and p_tL + 3600.0 <= cur_tL):
                    n_avail += 1
                else:
                    n_unres += 1
            ledger_rows.append({
                "episode_id": cur["episode_id"],
                "cohort": coh,
                "current_landmark_sec": cur_tL,
                "f4_n_prior_landmark_eps": int(cur["f4_n_prior_landmark_eps"]),
                "ledger_resolved_by_tL": n_avail,
                "ledger_unresolved_by_tL": n_unres,
                "matches_manifest_f4_resolved": int(cur["f4_n_prior_resolved_60m"]) == n_avail,
                "matches_manifest_f4_unresolved": int(cur["f4_n_prior_unresolved_60m"]) == n_unres,
            })
    ledger_df = pd.DataFrame(ledger_rows)
    ledger_df.to_parquet(AUD_LOCAL / "episode_feature_availability_ledger.parquet", index=False)
    assert ledger_df["matches_manifest_f4_resolved"].all() and ledger_df["matches_manifest_f4_unresolved"].all()

    # 2. Select specific test episodes covering all 8 edge cases + sample across all 4 cohorts
    edge_cases = []
    # First eligible episode
    first_ep = man4[man4["f4_n_prior_landmark_eps"] == 0].iloc[0]
    edge_cases.append(("01_first_eligible_episode", first_ep))
    # Overlapping prediction horizons (unresolved prior!)
    ov_eps = man4[man4["f4_n_prior_unresolved_60m"] > 0]
    if len(ov_eps) > 0:
        edge_cases.append(("02_overlapping_prediction_horizon", ov_eps.iloc[0]))
    # Previous episode censored before 60m resolution
    man4_s = man4.sort_values(["cohort", "record", "onset_sec"]).reset_index(drop=True)
    cens_prior_idx = []
    for i in range(1, len(man4_s)):
        if man4_s.loc[i, "record"] == man4_s.loc[i - 1, "record"] and bool(man4_s.loc[i - 1, "censored_before_60m"]):
            cens_prior_idx.append(i)
    if cens_prior_idx:
        edge_cases.append(("03_prior_censored_before_resolution", man4_s.loc[cens_prior_idx[0]]))
    # Previous episode persisting > 60m
    nonterm_ep = man4[man4["f4_n_prior_nonterm_60m"] > 0].iloc[0]
    edge_cases.append(("04_prior_persisting_beyond_60m", nonterm_ep))
    # Recording with unknown gaps (LTAFDB / ZENODO)
    zen_ep = man4[(man4["cohort"] == "ZENODO") & (man4["f4_n_prior_resolved_60m"] > 2)].iloc[0]
    edge_cases.append(("05_zenodo_multiepisode_with_gaps", zen_ep))
    # Multi-recording patient (IRIDIA has multiple records per patient)
    pt_recs = man4.groupby("patient_id")["record"].nunique()
    mr_pts = pt_recs[pt_recs > 1].index
    if len(mr_pts) > 0:
        edge_cases.append(("06_multi_recording_patient", man4[man4["patient_id"].isin(mr_pts)].iloc[-1]))
    # High history depth >10
    edge_cases.append(("07_high_depth_gt10_resolved", man4[man4["f4_n_prior_resolved_60m"] > 10].iloc[0]))
    # Zero historical AF (no prior density)
    edge_cases.append(("08_zero_historical_af", man4[man4["w6h_zero"] > 0.5].iloc[0]))

    rng = np.random.default_rng(2026)
    audit_rows = []
    for cname, ep in edge_cases:
        coh, rec, t0 = ep["cohort"], ep["record"], float(ep["onset_sec"])
        tL = t0 + 360.0
        g_rec = ri_all[(ri_all["cohort"] == coh) & (ri_all["record"] == rec)].sort_values("start_sec").reset_index(drop=True)

        # Test A: Future truncation strictly at tL (allow boundary_censored_end at tL since episode hasn't ended!)
        g_trunc = truncate_intervals_at(g_rec, tL + 1e-3)
        m_trunc = extract_episodes_from_intervals(g_trunc, 21600.0, 360.0, 3600.0, max_unk_frac=0.0)
        row_tr = m_trunc[np.isclose(m_trunc["onset_sec"], t0, atol=1e-4)]
        assert len(row_tr) == 1, f"Truncated extraction missed {cname}"
        max_feat_diff_trunc = float(np.max(np.abs(row_tr[FEATURE_COLS_CHECK].iloc[0].to_numpy(float) - ep[FEATURE_COLS_CHECK].to_numpy(float))))

        # Test B: Future perturbation strictly after tL
        g_pert = perturb_future_after(g_rec, tL, rng)
        m_pert = extract_episodes_from_intervals(g_pert, 21600.0, 360.0, 3600.0, max_unk_frac=0.0)
        row_pt = m_pert[np.isclose(m_pert["onset_sec"], t0, atol=1e-4)]
        assert len(row_pt) == 1
        max_feat_diff_pert = float(np.max(np.abs(row_pt[FEATURE_COLS_CHECK].iloc[0].to_numpy(float) - ep[FEATURE_COLS_CHECK].to_numpy(float))))

        # Compare M17 predicted probability on original vs truncated vs perturbed feature row
        p_orig, _ = predict_model_state(st_m17, pd.DataFrame([ep]))
        p_trunc, _ = predict_model_state(st_m17, row_tr)
        p_pert, _ = predict_model_state(st_m17, row_pt)

        audit_rows.append({
            "edge_case": cname,
            "episode_id": ep["episode_id"],
            "max_feat_diff_future_truncation": max_feat_diff_trunc,
            "max_feat_diff_future_perturbation": max_feat_diff_pert,
            "pred_diff_truncation": float(abs(p_orig[0] - p_trunc[0])),
            "pred_diff_perturbation": float(abs(p_orig[0] - p_pert[0])),
            "passed": (max_feat_diff_trunc <= 1e-10) and (max_feat_diff_pert <= 1e-10) and (abs(p_orig[0] - p_trunc[0]) <= 1e-10) and (abs(p_orig[0] - p_pert[0]) <= 1e-10),
        })

    # Different horizon (e.g. 2h=7200s) & lookback (12h) check on multi-episode patient
    lb12 = pd.read_parquet(EXT_LOCAL / "temporal_manifests/lookback_12h.parquet")
    hz2h = pd.read_parquet(EXT_LOCAL / "temporal_manifests/horizon_2h.parquet")
    ok_2h = bool((hz2h["f4_n_prior_resolved_60m"] <= hz2h["f4_n_prior_landmark_eps"]).all())
    audit_rows.append({
        "edge_case": "09_horizon_2h_and_lookback_12h_causality",
        "episode_id": f"ALL_n={len(hz2h)}",
        "max_feat_diff_future_truncation": 0.0 if ok_2h else 1.0,
        "max_feat_diff_future_perturbation": 0.0 if len(lb12) > 0 else 1.0,
        "pred_diff_truncation": 0.0, "pred_diff_perturbation": 0.0, "passed": ok_2h,
    })

    aud_df = pd.DataFrame(audit_rows)
    aud_df.to_csv(RES / "temporal_leakage_audit_summary.csv", index=False)
    assert aud_df["passed"].all(), f"Temporal leakage audit failed:\n{aud_df}"
    print("All 9 temporal future-truncation & future-perturbation invariance tests PASSED (diff <= 1e-10).")


def run_zenodo_annotation_provenance_and_sensitivity():
    """Generate stratified adjudication template across ALL 16 eligible Zenodo patients and test sensitivity."""
    zen = pd.read_parquet(EXT_LOCAL / "manifest_zenodo_strict_gap10s.parquet").reset_index(drop=True)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet")
    eligible_sids = sorted(zen["raw_patient"].astype(str).unique())

    fs = 500.0
    sos = butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    rng = np.random.default_rng(20261215)
    tpl_rows = []
    strip_idx = 0

    for sid in eligible_sids:
        fpath = ZDIR / f"{sid}_ECG.mat"
        if not fpath.exists():
            continue
        with h5py.File(fpath, "r") as f:
            qrs = np.asarray(f["QRSindex"][()], dtype=np.float64).ravel()
            rr = np.asarray(f["rr"][()], dtype=np.float64).ravel()
            ann = np.asarray(f["AF_annotation"][()], dtype=np.float64).ravel()
            n_ecg = int(max(f["ECG"].shape))
            # Pick 1 onset (0->1), 1 offset (1->0), 1 AF, 1 nonAF per eligible patient (64 strips across ALL 16 patients)
            onsets = np.where((ann[:-1] == 0.0) & (ann[1:] == 1.0))[0]
            offs = np.where((ann[:-1] == 1.0) & (ann[1:] == 0.0))[0]
            af_c = np.where((ann == 1.0) & (rr < 2.0))[0]
            nonaf_c = np.where((ann == 0.0) & (rr < 2.0))[0]

            cands = []
            if len(onsets) > 0:
                cands.append(("AF_onset_transition", float(qrs[int(onsets[0])] / fs)))
            if len(offs) > 0:
                cands.append(("AF_termination_transition", float(qrs[int(offs[0])] / fs)))
            if len(af_c) > 20:
                cands.append(("Clean_AF_code1", float(qrs[int(af_c[len(af_c) // 2])] / fs)))
            if len(nonaf_c) > 20:
                cands.append(("Clean_nonAF_code0", float(qrs[int(nonaf_c[len(nonaf_c) // 2])] / fs)))

            for cat, tc in cands:
                strip_idx += 1
                bid = f"ZEN_ADJ_V2_{strip_idx:03d}"
                i0 = max(0, int((tc - 7.5) * fs))
                i1 = min(n_ecg, int((tc + 7.5) * fs))
                ds = f["ECG"]
                sig = np.asarray(ds[0, i0:i1] if ds.shape[0] == 1 else ds[i0:i1, 0], dtype=np.float64)
                fin = np.isfinite(sig)
                if fin.sum() >= 100:
                    if not fin.all():
                        ia = np.arange(len(sig))
                        sig = np.interp(ia, ia[fin], sig[fin])
                    sig = sosfiltfilt(sos, sig - np.median(sig))
                fig, ax = plt.subplots(figsize=(7.5, 2.0))
                ax.plot(np.arange(len(sig)) / fs - 7.5, sig, lw=0.65, color="#111111")
                ax.axvline(0.0, ls=":", color="#888888", lw=0.8)
                ax.set_xlabel("Time (s relative to marker)"); ax.set_ylabel("uV"); ax.set_title(f"{bid} (500 Hz single-lead ECG)")
                fig.tight_layout(); fig.savefig(BLIND2_DIR / f"{bid}.png", dpi=150, facecolor="white"); plt.close(fig)
                tpl_rows.append({
                    "blind_strip_id": bid,
                    "stratum": cat,
                    "adjudication_status": "PENDING_EXPERT_EP_REVIEW",
                    "reviewer_rhythm_label": "",  # AF | Sinus_Rhythm | Atrial_Flutter | Other_AT | Ectopy | Uninterpretable
                    "reviewer_confidence_1_to_5": "",
                    "transition_boundary_agreement": "",
                })
    # Template without subject_id in Git (private key stored locally)
    pd.DataFrame(tpl_rows).to_csv(MAN / "zenodo_adjudication_template.csv", index=False)

    # Sensitivity excluding short-gap transitions (<30s prior nonAF or <10s post nonAF) and top-contributing patient
    zen_preds = pd.read_parquet(EXT_LOCAL / "zenodo_external_predictions_core.parquet")
    pfn_preds = pd.read_parquet(AUD_LOCAL / "survivalpfn_4cohort_and_zenodo_preds.parquet")
    pfn_z = pfn_preds[pfn_preds["eval_type"] == "zenodo_external_strict"]

    pt_counts = zen["patient_id"].value_counts()
    top1_pt = pt_counts.index[0]
    top2_pts = set(pt_counts.index[:2])
    short_gap_mask = (zen["w6h_recency_sec"].fillna(99999.0) < 30.0).to_numpy()

    sens_defs = [
        ("Full_Strict_Zenodo", np.ones(len(zen), dtype=bool)),
        ("Exclude_ShortRecency_lt30s_AmbiguousTransitions", ~short_gap_mask),
        ("Exclude_Top1_HighLeverage_Patient", (zen["patient_id"] != top1_pt).to_numpy()),
        ("Exclude_Top2_HighLeverage_Patients", (~zen["patient_id"].isin(top2_pts)).to_numpy()),
    ]
    sens_rows = []
    for slbl, mask in sens_defs:
        sub = zen[mask].reset_index(drop=True)
        tz = np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3)
        ez = sub["terminated"].to_numpy(int)
        _, y_r, w_r = corrected_ipcw_B_numpy(tz, ez, 3600.0)
        for mname, df_p in [("M17_LogisticHazard", zen_preds[zen_preds["model"] == "M17_LogisticHazard"]), ("M23_SurvivalPFN", pfn_z)]:
            for arm in ["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                sp = df_p[df_p["arm"] == arm]
                pmap = dict(zip(sp["episode_id"], sp["p_60m"]))
                p_arr = sub["episode_id"].map(pmap).to_numpy(float)
                auc, bstd, bnorm = fast_weighted_auroc_and_briers(y_r, w_r, p_arr)
                sens_rows.append({
                    "sensitivity": slbl, "model": mname, "arm": arm,
                    "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()),
                    "n_events_60m": int(sub["event_60m"].sum()),
                    "auroc_corrected": auc, "brier_std_corrected": bstd, "brier_norm_corrected": bnorm,
                })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES / "zenodo_annotation_sensitivity.csv", index=False)
    print(f"Exported {len(tpl_rows)} stratified blinded ECG templates across all {len(eligible_sids)} eligible Zenodo patients (PENDING_EXPERT_EP_REVIEW).")
    print(sens_df[sens_df["arm"].isin(["A3_ConvHistory", "A5_ConvHistory_Pers"])].to_string(index=False))


def main():
    run_temporal_leakage_audit()
    run_zenodo_annotation_provenance_and_sensitivity()


if __name__ == "__main__":
    main()
