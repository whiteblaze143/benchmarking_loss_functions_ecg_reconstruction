#!/usr/bin/env python3
"""
Experiment 6 & 7: Episode Definition Reconciliation and Outcome/Landmark Ledger.
Outputs:
  - episode_definition_reconciliation.csv
  - outcome_definition_ledger.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_mundlak_cox(df: pd.DataFrame, time_col: str, event_col: str):
    """Fit cohort-stratified Mundlak Cox model with patient-clustered SEs."""
    d = df.dropna(subset=[time_col, event_col, "w6h_density", "w6h_burden"]).copy()
    d = d[d[time_col] > 0].copy()
    if len(d) < 30 or d[event_col].sum() < 10 or d["patient"].nunique() < 10:
        return {
            "hr_within": np.nan, "p_within": np.nan,
            "hr_between": np.nan, "p_between": np.nan,
            "p_diff": np.nan,
        }
    pt_means = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d["dens_B"] = pt_means["w6h_density"] * 10.0
    d["dens_W"] = (d["w6h_density"] - pt_means["w6h_density"]) * 10.0
    d["burd_B"] = pt_means["w6h_burden"] * 10.0
    d["burd_W"] = (d["w6h_burden"] - pt_means["w6h_burden"]) * 10.0

    X = d[["dens_W", "dens_B", "burd_W", "burd_B"]].values
    if np.std(d["dens_W"]) < 1e-8 or np.std(d["dens_B"]) < 1e-8:
        return {
            "hr_within": np.nan, "p_within": np.nan,
            "hr_between": np.nan, "p_between": np.nan,
            "p_diff": np.nan,
        }
    try:
        mod = PHReg(
            d[time_col].values,
            X,
            status=d[event_col].astype(int).values,
            strata=d["cohort"].values,
            ties="efron",
        )
        res = mod.fit(groups=d["patient"].values)
        b = res.params
        cov = res.cov_params()
        se_w = np.sqrt(cov[0, 0])
        se_b = np.sqrt(cov[1, 1])
        from scipy.stats import norm
        p_w = float(2 * norm.sf(abs(b[0] / se_w))) if se_w > 0 else np.nan
        p_b = float(2 * norm.sf(abs(b[1] / se_b))) if se_b > 0 else np.nan
        diff = b[0] - b[1]
        var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        p_diff = float(2 * norm.sf(abs(diff / np.sqrt(var_diff)))) if var_diff > 0 else np.nan
        return {
            "hr_within": float(np.exp(b[0])),
            "p_within": p_w,
            "hr_between": float(np.exp(b[1])),
            "p_between": p_b,
            "p_diff": p_diff,
        }
    except Exception:
        return {
            "hr_within": np.nan, "p_within": np.nan,
            "hr_between": np.nan, "p_between": np.nan,
            "p_diff": np.nan,
        }


def build_bridged_episodes(ri: pd.DataFrame, bridge_sec: float, min_ep_sec: float, compute_density_min_dur: float = 360.0):
    """
    Reconstruct AF episodes from canonical rhythm intervals with bridging gap <= bridge_sec.
    Never bridges across 'unknown' intervals.
    Applies min_ep_sec filter to occupied_af_dur_sec (and tracks merged_elapsed_dur_sec).
    """
    episodes = []
    n_raw_af = 0
    n_merged_events = 0
    n_removed_short = 0

    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        starts = grp["start_sec"].values
        ends = grp["end_sec"].values
        rhy = grp["rhythm"].values
        rclass = grp["rhythm_class"].values
        rec_end = float(ends[-1])

        af_idx = np.where(rhy == "AF")[0]
        n_raw_af += len(af_idx)
        if len(af_idx) == 0:
            continue

        # Merge consecutive AF intervals if all intervening intervals are nonAF and sum <= bridge_sec
        runs = []
        cur_start = float(starts[af_idx[0]])
        cur_end = float(ends[af_idx[0]])
        cur_occ = float(ends[af_idx[0]] - starts[af_idx[0]])
        cur_first_i = int(af_idx[0])
        cur_last_i = int(af_idx[0])

        for k in range(1, len(af_idx)):
            prev_i = int(af_idx[k - 1])
            next_i = int(af_idx[k])
            inter_rhy = rhy[prev_i + 1 : next_i]
            gap_dur = float(starts[next_i] - ends[prev_i])
            if ("unknown" not in inter_rhy) and (gap_dur <= bridge_sec + 1e-9):
                cur_end = float(ends[next_i])
                cur_occ += float(ends[next_i] - starts[next_i])
                cur_last_i = next_i
                n_merged_events += 1
            else:
                runs.append((cur_start, cur_end, cur_occ, cur_first_i, cur_last_i))
                cur_start = float(starts[next_i])
                cur_end = float(ends[next_i])
                cur_occ = float(ends[next_i] - starts[next_i])
                cur_first_i = next_i
                cur_last_i = next_i
        runs.append((cur_start, cur_end, cur_occ, cur_first_i, cur_last_i))

        # Apply min_ep_sec filter on occupied AF duration
        kept_runs = []
        for r in runs:
            if r[2] >= min_ep_sec - 1e-9 and r[2] > 0:
                kept_runs.append(r)
            else:
                n_removed_short += 1

        # Build episode records with 6h lookback density/burden (using raw AF intervals)
        af_clips_all = list(zip(starts[rhy == "AF"], ends[rhy == "AF"]))
        unk_clips_all = list(zip(starts[rhy == "unknown"], ends[rhy == "unknown"]))

        for r_idx, (ep_start, ep_end, ep_occ, first_i, last_i) in enumerate(kept_runs):
            known_onset = (first_i > 0) and (rhy[first_i - 1] == "nonAF")
            terminated = (last_i < len(grp) - 1) and (rhy[last_i + 1] == "nonAF")
            next_rclass = str(rclass[last_i + 1]) if last_i < len(grp) - 1 else "END"
            # Confirmed sinus includes CONFIRMED_SINUS_N and SINUS_BRADYCARDIA? Check runs_g0 convention
            next_is_sinus = next_rclass in ("CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA")

            # Check 6h pre-onset window [ep_start - 21600, ep_start)
            full_6h = (ep_start >= 21600.0 - 1e-9)
            w_start = ep_start - 21600.0
            unk_6h = 0.0
            if full_6h:
                for us, ue in unk_clips_all:
                    if ue > w_start and us < ep_start:
                        unk_6h += min(ue, ep_start) - max(us, w_start)
            no_unk_6h = full_6h and (unk_6h <= 1e-9)

            w6h_burden = np.nan
            w6h_density = np.nan
            if no_unk_6h and known_onset and ((ep_end - ep_start) > compute_density_min_dur):
                clips = []
                af_6h = 0.0
                for cs, ce in af_clips_all:
                    if ce > w_start and cs < ep_start:
                        s0 = max(cs, w_start) - w_start
                        e0 = min(ce, ep_start) - w_start
                        if e0 > s0:
                            clips.append((s0, e0))
                            af_6h += (e0 - s0)
                w6h_burden = af_6h / 21600.0
                if 0.0 < w6h_burden < 1.0:
                    w6h_density = exact_density(clips, 21600.0)

            episodes.append({
                "cohort": cohort,
                "record": record,
                "patient": patient,
                "ep_start": ep_start,
                "ep_end": ep_end,
                "merged_dur_sec": ep_end - ep_start,
                "occupied_af_sec": ep_occ,
                "known_onset": known_onset,
                "terminated": terminated,
                "next_rclass": next_rclass,
                "next_is_sinus": next_is_sinus,
                "full_6h_no_unk": no_unk_6h,
                "w6h_burden": w6h_burden,
                "w6h_density": w6h_density,
                "rec_end": rec_end,
                "first_i": first_i,
                "last_i": last_i,
            })

    ep_df = pd.DataFrame(episodes)
    stats = {
        "n_raw_af_intervals": n_raw_af,
        "n_merged_gaps": n_merged_events,
        "n_removed_short": n_removed_short,
        "n_total_episodes": len(ep_df),
    }
    return ep_df, stats


def main():
    print("Loading canonical rhythm intervals...")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")

    # Verify runs_g0 terminates_to_confirmed_sinus mapping
    sinus_check = runs_g0.groupby("next_rhythm_class")["terminates_to_confirmed_sinus"].value_counts().to_dict()
    print("runs_g0 sinus mapping:", sinus_check)

    # =========================================================================
    # EXPERIMENT 6: Episode definition reconciliation
    # =========================================================================
    print("\n--- Running Experiment 6: Episode Definition Reconciliation ---")
    bridge_grid = [0.0, 5.0, 15.0, 30.0, 60.0]
    min_dur_grid = [0.0, 30.0, 60.0, 360.0]

    ep_rows = []
    base_known_6m = None
    for g in bridge_grid:
        for dmin in min_dur_grid:
            ep_df, st = build_bridged_episodes(ri, bridge_sec=g, min_ep_sec=dmin)
            known = ep_df[ep_df["known_onset"]].copy()
            lm_merged = known[known["merged_dur_sec"] > 360.0].copy()
            lm_occ = known[known["occupied_af_sec"] > 360.0].copy()

            # 60-min remaining time from 6-min landmark
            lm_merged["rem_sec"] = lm_merged["merged_dur_sec"] - 360.0
            lm_merged["time_60m"] = np.minimum(lm_merged["rem_sec"], 3600.0)
            lm_merged["ev_60m"] = ((lm_merged["terminated"]) & (lm_merged["rem_sec"] <= 3600.0)).astype(int)

            def_dens = lm_merged[lm_merged["full_6h_no_unk"] & lm_merged["w6h_density"].notna()].copy()
            if g == 0.0 and dmin == 0.0:
                base_known_6m = len(lm_merged)

            cox = fit_mundlak_cox(def_dens, "time_60m", "ev_60m")
            row = {
                "bridge_sec": g,
                "min_ep_sec": dmin,
                "n_raw_af_intervals": st["n_raw_af_intervals"],
                "n_merged_gaps": st["n_merged_gaps"],
                "n_removed_short": st["n_removed_short"],
                "n_total_episodes": st["n_total_episodes"],
                "n_known_onset": len(known),
                "n_6m_landmark_merged": len(lm_merged),
                "n_6m_landmark_occupied": len(lm_occ),
                "delta_6m_vs_baseline": len(lm_merged) - (base_known_6m or len(lm_merged)),
                "n_defined_density": len(def_dens),
                "n_patients_defined_density": int(def_dens["patient"].nunique()) if len(def_dens) else 0,
                "n_events_60m": int(def_dens["ev_60m"].sum()) if len(def_dens) else 0,
                "n_censored_overall": int((~def_dens["terminated"]).sum()) if len(def_dens) else 0,
                **cox,
            }
            ep_rows.append(row)
            print(
                f"bridge={g:4.0f}s min_ep={dmin:3.0f}s | known={len(known):4d} | "
                f"lm_merged={len(lm_merged):3d} lm_occ={len(lm_occ):3d} | def_dens={len(def_dens):3d} ({row['n_patients_defined_density']} pts) | "
                f"HR_W={row['hr_within']:.3f} (p={row['p_within']:.4f}), HR_B={row['hr_between']:.3f} (p={row['p_between']:.4f})"
            )

    ep_rec_df = pd.DataFrame(ep_rows)
    ep_rec_df.to_csv(OUT_DIR / "episode_definition_reconciliation.csv", index=False)

    # =========================================================================
    # EXPERIMENT 7: Outcome / endpoint & landmark reconciliation
    # =========================================================================
    print("\n--- Running Experiment 7: Outcome & Landmark Ledger ---")
    # Pre-index per-record interval arrays for fast outcome construction
    rec_arrays = {}
    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        rec_arrays[(cohort, record, patient)] = {
            "starts": grp["start_sec"].values,
            "ends": grp["end_sec"].values,
            "rhy": grp["rhythm"].values,
            "rclass": grp["rhythm_class"].values,
        }

    # Base episodes at g=0, dmin=0
    ep0, _ = build_bridged_episodes(ri, bridge_sec=0.0, min_ep_sec=0.0, compute_density_min_dur=30.0)
    ep0_known = ep0[ep0["known_onset"]].copy()

    def eval_sustained_nonaf(row, min_nonaf_sec: float, landmark_sec: float, horizon_sec: float):
        """
        From landmark (ep_start + landmark_sec), determine time to first AF->nonAF transition
        where the subsequent nonAF run lasts >= min_nonaf_sec (without intervening AF or unknown).
        Returns (time_sec, event_int, censored_before_h).
        """
        arr = rec_arrays[(row["cohort"], row["record"], row["patient"])]
        starts, ends, rhy, rclass = arr["starts"], arr["ends"], arr["rhy"], arr["rclass"]
        lm_t = row["ep_start"] + landmark_sec
        # Walk forward from first_i
        i = int(row["first_i"])
        n = len(rhy)
        # Find the first AF offset >= lm_t where nonAF lasts >= min_nonaf_sec
        cur_t = lm_t
        while i < n:
            if rhy[i] == "unknown":
                # Censored at unknown start
                dt = max(0.0, starts[i] - lm_t)
                return min(dt, horizon_sec), 0, (dt < horizon_sec)
            if rhy[i] == "nonAF" and ends[i] > lm_t:
                # Start of a nonAF run after lm_t
                nonaf_start = max(starts[i], lm_t)
                j = i
                while j < n and rhy[j] == "nonAF":
                    j += 1
                nonaf_end = ends[j - 1]
                nonaf_dur = nonaf_end - nonaf_start
                if nonaf_dur >= min_nonaf_sec - 1e-9:
                    # Event occurs at nonaf_start (AF offset)
                    dt = max(0.0, nonaf_start - lm_t)
                    if dt <= horizon_sec:
                        return dt, 1, False
                    else:
                        return horizon_sec, 0, False
                else:
                    # Short nonAF < min_nonaf_sec: check what follows
                    if j >= n or rhy[j] == "unknown":
                        dt = max(0.0, nonaf_end - lm_t)
                        return min(dt, horizon_sec), 0, (dt < horizon_sec)
                    # Followed by AF: continue loop from j
                    i = j
                    continue
            i += 1
        dt = max(0.0, ends[-1] - lm_t)
        return min(dt, horizon_sec), 0, (dt < horizon_sec)

    def eval_reinitiation_or_sustained(row, horizon_sec: float, mode: str):
        """
        For already-terminated episodes (from ep_end):
        mode == 'reinitiation': time from ep_end to next AF onset (censored at unknown or rec_end).
        mode == 'sustained_term_15m' / 'sustained_term_60m': binary indicator whether nonAF persists
          for >= 15m or >= 60m after ep_end without AF recurrence or unknown censoring.
        """
        arr = rec_arrays[(row["cohort"], row["record"], row["patient"])]
        starts, ends, rhy = arr["starts"], arr["ends"], arr["rhy"]
        t0 = row["ep_end"]
        i = int(row["last_i"]) + 1
        n = len(rhy)
        while i < n:
            if rhy[i] == "AF":
                dt = max(0.0, starts[i] - t0)
                if mode == "reinitiation":
                    return min(dt, horizon_sec), int(dt <= horizon_sec), False
                else:
                    req = 900.0 if mode == "sustained_term_15m" else 3600.0
                    return (1 if dt >= req - 1e-9 else 0), True
            if rhy[i] == "unknown":
                dt = max(0.0, starts[i] - t0)
                if mode == "reinitiation":
                    return min(dt, horizon_sec), 0, (dt < horizon_sec)
                else:
                    req = 900.0 if mode == "sustained_term_15m" else 3600.0
                    if dt >= req - 1e-9:
                        return 1, True
                    return 0, False  # unknown before req
            i += 1
        dt = max(0.0, ends[-1] - t0)
        if mode == "reinitiation":
            return min(dt, horizon_sec), 0, (dt < horizon_sec)
        else:
            req = 900.0 if mode == "sustained_term_15m" else 3600.0
            if dt >= req - 1e-9:
                return 1, True
            return 0, False

    outcome_rows = []

    # 1. Horizons at primary 6-min landmark (360s)
    for out_name, min_nonaf, sinus_only in [
        ("A_any_nonAF", 0.0, False),
        ("B_sustained_nonAF_30s", 30.0, False),
        ("C_sustained_nonAF_60s", 60.0, False),
        ("D_sustained_nonAF_5m", 300.0, False),
        ("E_confirmed_sinus_only", 0.0, True),
    ]:
        horizons = [900.0, 1800.0, 3600.0, 7200.0] if out_name == "A_any_nonAF" else [3600.0]
        for H in horizons:
            sub = ep0_known[ep0_known["merged_dur_sec"] > 360.0].copy()
            if out_name == "A_any_nonAF" or out_name == "E_confirmed_sinus_only":
                rem = sub["merged_dur_sec"] - 360.0
                t_col = np.minimum(rem, H)
                if sinus_only:
                    ev_col = ((sub["terminated"]) & (sub["next_is_sinus"]) & (rem <= H)).astype(int)
                else:
                    ev_col = ((sub["terminated"]) & (rem <= H)).astype(int)
                cens_col = (~sub["terminated"]) & (rem < H)
            else:
                res = [eval_sustained_nonaf(r, min_nonaf, 360.0, H) for _, r in sub.iterrows()]
                t_col = np.array([x[0] for x in res])
                ev_col = np.array([x[1] for x in res], dtype=int)
                cens_col = np.array([x[2] for x in res], dtype=bool)
            sub["t_eval"] = t_col
            sub["ev_eval"] = ev_col
            sub["cens_before_h"] = cens_col

            def_d = sub[sub["full_6h_no_unk"] & sub["w6h_density"].notna()].copy()
            cox = fit_mundlak_cox(def_d, "t_eval", "ev_eval")
            outcome_rows.append({
                "outcome": out_name,
                "landmark_sec": 360.0,
                "horizon_sec": H,
                "n_landmark_episodes": len(sub),
                "n_defined_density": len(def_d),
                "n_patients_def": int(def_d["patient"].nunique()),
                "n_events_def": int(def_d["ev_eval"].sum()),
                "n_censored_before_h_def": int(def_d["cens_before_h"].sum()),
                "event_rate_def": float(def_d["ev_eval"].mean()) if len(def_d) else np.nan,
                **cox,
            })

    # 2. Landmarks at 60-min horizon for Outcome A
    for L in [30.0, 60.0, 360.0, 1800.0, 3600.0]:
        if L == 360.0:
            continue  # already included above
        sub = ep0_known[ep0_known["merged_dur_sec"] > L].copy()
        rem = sub["merged_dur_sec"] - L
        sub["t_eval"] = np.minimum(rem, 3600.0)
        sub["ev_eval"] = ((sub["terminated"]) & (rem <= 3600.0)).astype(int)
        sub["cens_before_h"] = (~sub["terminated"]) & (rem < 3600.0)
        def_d = sub[sub["full_6h_no_unk"] & sub["w6h_density"].notna()].copy()
        cox = fit_mundlak_cox(def_d, "t_eval", "ev_eval")
        outcome_rows.append({
            "outcome": "A_any_nonAF",
            "landmark_sec": L,
            "horizon_sec": 3600.0,
            "n_landmark_episodes": len(sub),
            "n_defined_density": len(def_d),
            "n_patients_def": int(def_d["patient"].nunique()),
            "n_events_def": int(def_d["ev_eval"].sum()),
            "n_censored_before_h_def": int(def_d["cens_before_h"].sum()),
            "event_rate_def": float(def_d["ev_eval"].mean()) if len(def_d) else np.nan,
            **cox,
        })

    # 3. Reinitiation (Outcome F) and Sustained Termination (Outcome G) among terminated 6m episodes
    term6m = ep0_known[(ep0_known["merged_dur_sec"] > 360.0) & (ep0_known["terminated"])].copy()
    for H in [900.0, 3600.0]:
        res = [eval_reinitiation_or_sustained(r, H, "reinitiation") for _, r in term6m.iterrows()]
        term6m["t_eval"] = [x[0] for x in res]
        term6m["ev_eval"] = [x[1] for x in res]
        term6m["cens_before_h"] = [x[2] for x in res]
        def_d = term6m[term6m["full_6h_no_unk"] & term6m["w6h_density"].notna()].copy()
        cox = fit_mundlak_cox(def_d, "t_eval", "ev_eval")
        outcome_rows.append({
            "outcome": f"F_reinitiation_{int(H/60)}m",
            "landmark_sec": 360.0,
            "horizon_sec": H,
            "n_landmark_episodes": len(term6m),
            "n_defined_density": len(def_d),
            "n_patients_def": int(def_d["patient"].nunique()),
            "n_events_def": int(def_d["ev_eval"].sum()),
            "n_censored_before_h_def": int(def_d["cens_before_h"].sum()),
            "event_rate_def": float(def_d["ev_eval"].mean()) if len(def_d) else np.nan,
            **cox,
        })

    for mode, label in [("sustained_term_15m", "G_sustained_term_15m"), ("sustained_term_60m", "G_sustained_term_60m")]:
        res = [eval_reinitiation_or_sustained(r, 3600.0, mode) for _, r in term6m.iterrows()]
        term6m["sust_ok"] = [x[0] for x in res]
        term6m["obs_ok"] = [x[1] for x in res]
        def_d = term6m[term6m["full_6h_no_unk"] & term6m["w6h_density"].notna() & term6m["obs_ok"]].copy()
        outcome_rows.append({
            "outcome": label,
            "landmark_sec": 360.0,
            "horizon_sec": 900.0 if "15m" in label else 3600.0,
            "n_landmark_episodes": int(term6m["obs_ok"].sum()),
            "n_defined_density": len(def_d),
            "n_patients_def": int(def_d["patient"].nunique()),
            "n_events_def": int(def_d["sust_ok"].sum()),
            "n_censored_before_h_def": int((~term6m[term6m["full_6h_no_unk"] & term6m["w6h_density"].notna()]["obs_ok"]).sum()),
            "event_rate_def": float(def_d["sust_ok"].mean()) if len(def_d) else np.nan,
            "hr_within": np.nan, "p_within": np.nan, "hr_between": np.nan, "p_between": np.nan, "p_diff": np.nan,
        })

    out_df = pd.DataFrame(outcome_rows)
    out_df.to_csv(OUT_DIR / "outcome_definition_ledger.csv", index=False)
    print("\nOutcome ledger summary:")
    print(out_df[["outcome", "landmark_sec", "horizon_sec", "n_defined_density", "n_events_def", "hr_within", "p_within", "hr_between", "p_between", "p_diff"]].to_string(index=False))


if __name__ == "__main__":
    main()
