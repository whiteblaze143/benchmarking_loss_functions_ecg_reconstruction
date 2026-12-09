#!/home/mithunmanivannan/.venv/bin/python3
"""
Stage A: Clinical Endpoint Feasibility, Follow-Up/Missingness Selection,
Future 6h AF Exposure Manifest, Decomposition, Durable Recovery, and
Sustained Reinitiation Manifests (prior to any predictive modeling).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
CLOSEOUT = ROOT / "experiments/density_af_measurement_audit_v1_1/closeout"
OUT_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clip_sum(clips: list[tuple[float, float]], t0: float, t1: float) -> float:
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    pv = pd.read_csv(CLOSEOUT / "primary_618_endpoint_validity.csv")

    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    # Index raw AF, unknown, and sinus intervals per record
    rec_clips = {}
    for k, g in ri_by_rec.items():
        af = g[g["rhythm"] == "AF"]
        unk = g[g["rhythm"] == "unknown"]
        nonaf = g[g["rhythm"] == "nonAF"]
        sinus = g[g["rhythm_class"].isin(["CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA"])]
        rec_clips[k] = {
            "af": list(zip(af["start_sec"].values, af["end_sec"].values)),
            "unk": list(zip(unk["start_sec"].values, unk["end_sec"].values)),
            "nonaf": list(zip(nonaf["start_sec"].values, nonaf["end_sec"].values)),
            "sinus": list(zip(sinus["start_sec"].values, sinus["end_sec"].values)),
            "harm_af": list(zip(runs_by_rec[k]["onset_sec"].values, runs_by_rec[k]["offset_sec"].values)) if k in runs_by_rec else [],
        }

    # Merge pv landmark state onto pe
    pv_map = {(r["cohort"], r["record"], round(float(r["onset_sec"]), 6)): r["rhythm_at_landmark"] for _, r in pv.iterrows()}

    # =========================================================================
    # 1. Build Future AF Exposure Manifest (from 618 landmarks, flagging active AF)
    # =========================================================================
    exp_rows = []
    for idx, r in pe.iterrows():
        coh, rec = r["cohort"], r["record"]
        ep_s, ep_e = float(r["onset_sec"]), float(r["offset_sec"])
        t_L = ep_s + 360.0
        rec_end = float(rec_ends[(coh, rec)])
        rhy_lm = pv_map[(coh, rec, round(ep_s, 6))]
        active_af_lm = (rhy_lm == "AF")
        rc = rec_clips[(coh, rec)]
        g_ri = ri_by_rec[(coh, rec)]

        row_d = dict(r)
        row_d["rhythm_at_landmark"] = rhy_lm
        row_d["active_af_at_landmark"] = active_af_lm
        row_d["rec_end_sec"] = rec_end

        for H_h, lbl in [(1, "1h"), (3, "3h"), (6, "6h"), (12, "12h")]:
            H_sec = H_h * 3600.0
            t1 = t_L + H_sec
            obs_end = min(t1, rec_end)
            beyond_rec = max(0.0, t1 - rec_end)
            unk_in_rec = clip_sum(rc["unk"], t_L, obs_end)
            unk_tot = unk_in_rec + beyond_rec
            af_obs = clip_sum(rc["af"], t_L, obs_end)
            harm_af_obs = clip_sum(rc["harm_af"], t_L, obs_end)
            row_d[f"complete_{lbl}"] = (unk_tot <= 1e-6)
            row_d[f"unknown_sec_{lbl}"] = unk_tot
            row_d[f"future_af_min_{lbl}"] = af_obs / 60.0
            row_d[f"future_burden_lower_{lbl}"] = af_obs / H_sec
            row_d[f"future_burden_upper_{lbl}"] = (af_obs + unk_tot) / H_sec
            row_d[f"harmonized_future_af_min_{lbl}"] = harm_af_obs / 60.0

        # Detailed 6h decomposition [t_L, t_L + 21600)
        t1_6h = t_L + 21600.0
        obs_end_6h = min(t1_6h, rec_end)
        # Index remaining AF occupancy in [t_L, min(ep_e, obs_end_6h))
        idx_af_sec = clip_sum(rc["af"], t_L, min(ep_e, obs_end_6h))
        tot_af_sec_6h = row_d["future_af_min_6h"] * 60.0
        rec_af_sec = max(0.0, tot_af_sec_6h - idx_af_sec)
        nonaf_sec = clip_sum(rc["nonaf"], t_L, obs_end_6h)

        # Subsequent AF episodes starting in [ep_e, obs_end_6h) (from runs_g0)
        g_runs = runs_by_rec.get((coh, rec), pd.DataFrame())
        sub_runs = g_runs[(g_runs["onset_sec"] >= ep_e - 1e-6) & (g_runs["onset_sec"] < obs_end_6h)] if len(g_runs) else pd.DataFrame()
        n_sub_ep = len(sub_runs)
        if n_sub_ep > 0:
            clipped_durs = np.minimum(sub_runs["offset_sec"].values, obs_end_6h) - sub_runs["onset_sec"].values
            longest_later_min = float(np.max(clipped_durs) / 60.0)
            new_gt1h = bool(np.any(clipped_durs > 3600.0))
            new_ge6m = bool(np.any(clipped_durs >= 360.0))
        else:
            longest_later_min = 0.0
            new_gt1h = False
            new_ge6m = False

        idx_tot_dur_in_win = min(ep_e, obs_end_6h) - ep_s
        idx_gt1h = bool(idx_tot_dur_in_win > 3600.0)

        # Landmark recovery: >= 60m (3600s) continuous known nonAF completely inside [t_L, t1_6h)
        recov_60m_in_6h = False
        # Build merged contiguous nonAF intervals inside [t_L, obs_end_6h)
        na_sub = g_ri[(g_ri["rhythm"] == "nonAF") & (g_ri["end_sec"] > t_L) & (g_ri["start_sec"] < obs_end_6h)]
        if len(na_sub) > 0:
            cur_s, cur_e = None, None
            for _, nr in na_sub.iterrows():
                s0, e0 = max(float(nr["start_sec"]), t_L), min(float(nr["end_sec"]), obs_end_6h)
                if cur_s is None:
                    cur_s, cur_e = s0, e0
                elif s0 <= cur_e + 1e-6:
                    cur_e = max(cur_e, e0)
                else:
                    if cur_e - cur_s >= 3600.0 - 1e-6:
                        recov_60m_in_6h = True
                    cur_s, cur_e = s0, e0
            if cur_s is not None and (cur_e - cur_s >= 3600.0 - 1e-6):
                recov_60m_in_6h = True

        row_d.update({
            "future_index_rem_min_6h": idx_af_sec / 60.0,
            "future_recurrent_af_min_6h": rec_af_sec / 60.0,
            "future_n_subseq_af_ep_6h": int(n_sub_ep),
            "future_longest_later_af_min_6h": longest_later_min,
            "future_nonaf_min_6h": nonaf_sec / 60.0,
            "prop_future_af_from_recurrence": (rec_af_sec / tot_af_sec_6h) if tot_af_sec_6h > 1e-9 else 0.0,
            "prolonged_index_gt1h_in_6h": idx_gt1h,
            "prolonged_new_gt1h_in_6h": new_gt1h,
            "prolonged_any_gt1h_in_6h": bool(idx_gt1h or new_gt1h),
            "new_ge6m_in_6h": new_ge6m,
            "landmark_recovery_60m_in_6h": recov_60m_in_6h,
            "first_term_within_1h": bool(r["terminated"]) and (float(r["remaining_sec"]) <= 3600.0),
        })
        exp_rows.append(row_d)

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_parquet(OUT_DIR / "future_af_exposure_manifest.parquet", index=False)

    # =========================================================================
    # 2. Offset-Landmarked Durable Recovery & Sustained Reinitiation Manifests
    # =========================================================================
    term_runs = runs_g0[(~runs_g0["boundary_censored_start"]) & (~runs_g0["boundary_censored_end"])].copy()
    off_rows = []
    for _, r in term_runs.iterrows():
        coh, rec = r["cohort"], r["record"]
        pt = f"{coh}:{r['patient']}"
        t_off = float(r["offset_sec"])
        rec_end = float(rec_ends[(coh, rec)])
        rc = rec_clips[(coh, rec)]
        g_ri = ri_by_rec[(coh, rec)]
        t1_6h = t_off + 21600.0
        obs_end = min(t1_6h, rec_end)
        beyond = max(0.0, t1_6h - rec_end)
        unk_tot = clip_sum(rc["unk"], t_off, obs_end) + beyond
        complete_6h = (unk_tot <= 1e-6)

        # Next AF onset after t_off
        g_runs = runs_by_rec[(coh, rec)]
        nxt_af = g_runs[g_runs["onset_sec"] > t_off + 1e-6]
        if len(nxt_af) > 0:
            t_reinit = float(nxt_af.iloc[0]["onset_sec"]) - t_off
            reinit_any_1h = (t_reinit <= 3600.0)
            reinit_any_6h = (t_reinit <= 21600.0)
        else:
            t_reinit = obs_end - t_off
            reinit_any_1h, reinit_any_6h = False, False

        # Any AF attaining >=6m or >1h completely within [t_off, t_off + 6h)
        in_win_af = nxt_af[nxt_af["onset_sec"] < obs_end] if len(nxt_af) else pd.DataFrame()
        if len(in_win_af) > 0:
            att_durs = np.minimum(in_win_af["offset_sec"].values, obs_end) - in_win_af["onset_sec"].values
            reinit_ge6m_6h = bool(np.any(att_durs >= 360.0))
            reinit_gt1h_6h = bool(np.any(att_durs > 3600.0))
        else:
            reinit_ge6m_6h, reinit_gt1h_6h = False, False

        # Durable non-AF: initial continuous nonAF run starting at t_off (until AF or unknown)
        after_ri = g_ri[g_ri["end_sec"] > t_off + 1e-6].reset_index(drop=True)
        nonaf_run_dur = 0.0
        sinus_run_dur = 0.0
        competing_nonsinus = False
        for _, ar in after_ri.iterrows():
            s0 = max(float(ar["start_sec"]), t_off)
            e0 = float(ar["end_sec"])
            if ar["rhythm"] == "nonAF":
                nonaf_run_dur += (e0 - s0)
            else:
                break
        if coh in ("SHDB", "LTAFDB"):
            for _, ar in after_ri.iterrows():
                s0 = max(float(ar["start_sec"]), t_off)
                e0 = float(ar["end_sec"])
                if ar["rhythm_class"] in ("CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA"):
                    sinus_run_dur += (e0 - s0)
                else:
                    if ar["rhythm"] == "nonAF":
                        competing_nonsinus = True
                    break

        off_rows.append({
            "cohort": coh, "record": rec, "patient": pt, "run_id": r["run_id"],
            "onset_sec": float(r["onset_sec"]), "offset_sec": t_off, "dur_sec": float(r["dur_sec"]),
            "full_6h_preonset": float(r["onset_sec"]) >= 21600.0 - 1e-9,
            "complete_6h_post": complete_6h,
            "time_to_reinit_sec": t_reinit,
            "reinit_any_1h": reinit_any_1h, "reinit_any_6h": reinit_any_6h,
            "reinit_ge6m_6h": reinit_ge6m_6h, "reinit_gt1h_6h": reinit_gt1h_6h,
            "initial_nonaf_dur_sec": nonaf_run_dur,
            "durable_nonaf_30m": complete_6h and (nonaf_run_dur >= 1800.0 - 1e-6),
            "durable_nonaf_60m": complete_6h and (nonaf_run_dur >= 3600.0 - 1e-6),
            "durable_nonaf_6h": complete_6h and (nonaf_run_dur >= 21600.0 - 1e-6),
            "initial_sinus_dur_sec": sinus_run_dur if coh in ("SHDB", "LTAFDB") else np.nan,
            "durable_sinus_60m": (coh in ("SHDB", "LTAFDB")) and complete_6h and (sinus_run_dur >= 3600.0 - 1e-6),
            "competing_nonsinus_before_sinus": competing_nonsinus,
        })

    off_df = pd.DataFrame(off_rows)
    off_df.to_parquet(OUT_DIR / "durable_recovery_manifest.parquet", index=False)
    off_df.to_parquet(OUT_DIR / "sustained_reinitiation_manifest.parquet", index=False)

    # =========================================================================
    # 3. Stage A Feasibility Ledger & Follow-Up / Missingness Ledger
    # =========================================================================
    act = exp_df[exp_df["active_af_at_landmark"]].copy()
    feas_rows = []
    for coh_lbl, sub in [("ALL", act), ("IRIDIA", act[act["cohort"] == "IRIDIA"]), ("SHDB", act[act["cohort"] == "SHDB"]), ("LTAFDB", act[act["cohort"] == "LTAFDB"])]:
        c6 = sub[sub["complete_6h"]].copy()
        # Non-overlapping 6h future windows per record
        nonov_idx = []
        for (_, _), g in c6.groupby(["cohort", "record"]):
            gs = g.sort_values("onset_sec")
            last_end = -1.0
            for i_r, rr in gs.iterrows():
                tL = float(rr["onset_sec"]) + 360.0
                if tL >= last_end - 1e-6:
                    nonov_idx.append(i_r)
                    last_end = tL + 21600.0
        c6_nonov = c6.loc[nonov_idx]
        c6_one_pt = c6.sort_values("onset_sec").groupby("patient").first()
        pt_stds = c6.groupby("patient")["future_af_min_6h"].std().dropna()
        n_pt_var = int((pt_stds > 1e-6).sum())

        feas_rows.append({
            "cohort": coh_lbl,
            "n_active_af_landmarks": len(sub),
            "n_patients_active": int(sub["patient"].nunique()),
            "n_complete_1h": int(sub["complete_1h"].sum()),
            "n_complete_3h": int(sub["complete_3h"].sum()),
            "n_complete_6h": len(c6),
            "n_patients_complete_6h": int(c6["patient"].nunique()),
            "n_complete_6h_defined_density": int(c6["w6h_density"].notna().sum()),
            "n_patients_6h_def_dens": int(c6.loc[c6["w6h_density"].notna(), "patient"].nunique()),
            "n_complete_12h": int(sub["complete_12h"].sum()),
            "n_patients_complete_12h": int(sub.loc[sub["complete_12h"], "patient"].nunique()),
            "n_nonoverlapping_6h_windows": len(c6_nonov),
            "n_patients_nonoverlapping_6h": int(c6_nonov["patient"].nunique()),
            "n_one_per_patient_6h": len(c6_one_pt),
            "n_patients_with_within_outcome_var": n_pt_var,
            "n_prolonged_gt1h_in_6h": int(c6["prolonged_any_gt1h_in_6h"].sum()),
            "n_landmark_recovery_60m_in_6h": int(c6["landmark_recovery_60m_in_6h"].sum()),
            "screen_pass_ge50_pts": int(c6["patient"].nunique()) >= 50,
        })
    feas_df = pd.DataFrame(feas_rows)
    feas_df.to_csv(OUT_DIR / "clinical_endpoint_feasibility.csv", index=False)
    print("=== STAGE A FEASIBILITY LEDGER ===")
    print(feas_df.to_string(index=False))

    # Follow-up & missingness attrition ledger
    f_rows = [
        {"stage": "1_frozen_6m_landmarks", "n_ep": len(exp_df), "n_pt": int(exp_df["patient"].nunique()), "notes": "All 618 frozen 6m landmarks"},
        {"stage": "2_active_AF_at_landmark", "n_ep": len(act), "n_pt": int(act["patient"].nunique()), "notes": "Excludes 3 LTAFDB nonAF-at-landmark exceptions"},
        {"stage": "3_complete_1h_followup", "n_ep": int(act["complete_1h"].sum()), "n_pt": int(act.loc[act["complete_1h"], "patient"].nunique()), "notes": "Complete known rhythm [t_L, t_L+1h)"},
        {"stage": "4_complete_3h_followup", "n_ep": int(act["complete_3h"].sum()), "n_pt": int(act.loc[act["complete_3h"], "patient"].nunique()), "notes": "Complete known rhythm [t_L, t_L+3h)"},
        {"stage": "5_complete_6h_followup_PRIMARY", "n_ep": int(act["complete_6h"].sum()), "n_pt": int(act.loc[act["complete_6h"], "patient"].nunique()), "notes": "Primary 6h observed-window population"},
        {"stage": "6_complete_6h_and_defined_density", "n_ep": int((act["complete_6h"] & act["w6h_density"].notna()).sum()), "n_pt": int(act.loc[act["complete_6h"] & act["w6h_density"].notna(), "patient"].nunique()), "notes": "Primary 6h + defined 6h pre-onset Charitos density"},
        {"stage": "7_complete_12h_followup", "n_ep": int(act["complete_12h"].sum()), "n_pt": int(act.loc[act["complete_12h"], "patient"].nunique()), "notes": "Complete known rhythm [t_L, t_L+12h)"},
    ]
    pd.DataFrame(f_rows).to_csv(OUT_DIR / "clinical_endpoint_followup_and_missingness.csv", index=False)

    # =========================================================================
    # 4. Reference-Only Decomposition & Discordance Table
    # =========================================================================
    c6_all = act[act["complete_6h"]].copy()
    dec_rows = []
    for scope, sub in [
        ("ALL_complete_6h", c6_all),
        ("IRIDIA", c6_all[c6_all["cohort"] == "IRIDIA"]),
        ("SHDB", c6_all[c6_all["cohort"] == "SHDB"]),
        ("LTAFDB", c6_all[c6_all["cohort"] == "LTAFDB"]),
        ("EXCL_LTAFDB", c6_all[c6_all["cohort"] != "LTAFDB"]),
        ("EarlyTerm_le1h", c6_all[c6_all["first_term_within_1h"]]),
        ("IndexPersist_gt1h", c6_all[~c6_all["first_term_within_1h"]]),
    ]:
        pt_means = sub.groupby("patient")[["future_af_min_6h", "future_index_rem_min_6h", "future_recurrent_af_min_6h"]].mean()
        dec_rows.append({
            "scope": scope, "n_ep": len(sub), "n_pt": int(sub["patient"].nunique()),
            "fut_af_min_median": float(sub["future_af_min_6h"].median()),
            "fut_af_min_iqr": f"{sub['future_af_min_6h'].quantile(0.25):.1f}-{sub['future_af_min_6h'].quantile(0.75):.1f}",
            "fut_af_min_mean": float(sub["future_af_min_6h"].mean()),
            "pt_weighted_mean_fut_af_min": float(pt_means["future_af_min_6h"].mean()),
            "index_rem_min_mean": float(sub["future_index_rem_min_6h"].mean()),
            "recurrent_af_min_mean": float(sub["future_recurrent_af_min_6h"].mean()),
            "pct_early_term_with_ge50pct_6h_af": float((sub["future_af_min_6h"] >= 180.0).mean() * 100.0),
            "pct_early_term_with_ge25pct_6h_af": float((sub["future_af_min_6h"] >= 90.0).mean() * 100.0),
            "pct_prolonged_gt1h": float(sub["prolonged_any_gt1h_in_6h"].mean() * 100.0),
            "pct_landmark_recovery_60m": float(sub["landmark_recovery_60m_in_6h"].mean() * 100.0),
        })
    dec_df = pd.DataFrame(dec_rows)
    dec_df.to_csv(OUT_DIR / "future_exposure_decomposition.csv", index=False)
    print("\n=== REFERENCE DECOMPOSITION & DISCORDANCE ===")
    print(dec_df[["scope", "n_ep", "n_pt", "fut_af_min_median", "fut_af_min_mean", "pt_weighted_mean_fut_af_min", "index_rem_min_mean", "recurrent_af_min_mean", "pct_early_term_with_ge50pct_6h_af"]].to_string(index=False))

    # Offset-landmarked summary
    off_c6 = off_df[off_df["complete_6h_post"]].copy()
    print(f"\nOffset-landmarked 6h follow-up: {len(off_c6)}/{len(off_df)} episodes ({off_c6['patient'].nunique()} pts)")
    for c_l, sg in [("ALL", off_c6), ("IRIDIA", off_c6[off_c6["cohort"] == "IRIDIA"]), ("SHDB", off_c6[off_c6["cohort"] == "SHDB"]), ("LTAFDB", off_c6[off_c6["cohort"] == "LTAFDB"])]:
        print(f"  {c_l:6s}: n={len(sg):4d} ({sg['patient'].nunique():3d} pts) | reinit_any_6h={sg['reinit_any_6h'].mean():.3f} | "
              f"reinit_ge6m_6h={sg['reinit_ge6m_6h'].mean():.3f} | durable_nonaf_60m={sg['durable_nonaf_60m'].mean():.3f} | durable_sinus_60m={sg['durable_sinus_60m'].mean():.3f}")


if __name__ == "__main__":
    main()
