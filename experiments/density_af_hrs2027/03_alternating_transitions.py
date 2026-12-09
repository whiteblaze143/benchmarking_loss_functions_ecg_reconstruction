#!/usr/bin/env python3
"""Experiment 3: Termination (AF -> nonAF) vs Reinitiation (nonAF -> AF) alternating process."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-6


def overlap_first_unknown(unknown: list[tuple[float, float]], t_start: float, t_end: float) -> float | None:
    """Return earliest unknown start inside (t_start, t_end) if any, else None."""
    earliest = None
    for a, b in unknown:
        if b > t_start + TOL and a < t_end - TOL:
            cand = max(t_start, a)
            if earliest is None or cand < earliest:
                earliest = cand
    return earliest


def fit_cox_transition(
    df: pd.DataFrame,
    dur_col: str,
    ev_col: str,
    cols: list[str],
    transition_label: str,
    exposure_spec: str,
    subgroup: str = "ALL",
) -> dict:
    work = df[[dur_col, ev_col, "patient", "cohort"] + cols].dropna().copy()
    work = work[work[dur_col] > 0].reset_index(drop=True)
    if len(work) < 20 or work[ev_col].sum() < 10:
        return dict(
            transition=transition_label,
            exposure_spec=exposure_spec,
            subgroup=subgroup,
            n_episodes=len(work),
            n_patients=int(work["patient"].nunique()) if len(work) else 0,
            n_events=int(work[ev_col].sum()) if len(work) else 0,
            density_hr_per_010=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            p_value=np.nan,
            burden_hr_per_010=np.nan,
            hawkes_mem_hr=np.nan,
        )
    cph = CoxPHFitter(penalizer=1e-3)
    cph.fit(
        work,
        duration_col=dur_col,
        event_col=ev_col,
        strata=["cohort"],
        cluster_col="patient",
        robust=True,
    )
    d_col = [c for c in cols if "density_10" in c][0]
    b_col = [c for c in cols if "burden_10" in c][0]
    hr = float(np.exp(cph.params_[d_col]))
    ci = cph.confidence_intervals_.loc[d_col]
    h_col = [c for c in cols if "exp_trans" in c]
    h_hr = float(np.exp(cph.params_[h_col[0]])) if h_col else np.nan
    return dict(
        transition=transition_label,
        exposure_spec=exposure_spec,
        subgroup=subgroup,
        n_episodes=len(work),
        n_patients=int(work["patient"].nunique()),
        n_events=int(work[ev_col].sum()),
        density_hr_per_010=hr,
        ci_low=float(np.exp(ci.iloc[0])),
        ci_high=float(np.exp(ci.iloc[1])),
        p_value=float(cph.summary.loc[d_col, "p"]),
        burden_hr_per_010=float(np.exp(cph.params_[b_col])),
        hawkes_mem_hr=h_hr,
    )


def main() -> None:
    recordings = pd.read_parquet(FROZEN / "stage1" / "beat_summary.parquet")
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes_raw = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    ep_df = pd.read_parquet(OUT_DIR / "density_af_episodes.parquet")
    lm = pd.read_csv(OUT_DIR / "density_af_landmark_manifest.csv")

    rec_dur_map = recordings.set_index(["cohort", "record"])["record_dur_sec"].to_dict()
    unknown_by_rec = {}
    for key, g in rhythms.groupby(["cohort", "record"]):
        g = g.sort_values("start_sec")
        unknown_by_rec[key] = list(
            g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)
        )

    runs_by_rec = {}
    for key, g in episodes_raw.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        runs_by_rec[key] = list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float)))

    # 1. Build Reinitiation Risk Set (nonAF -> AF starting at every completed known-onset episode offset)
    reinit_rows = []
    for row in ep_df.itertuples(index=False):
        if row.boundary_censored_end:
            continue
        key = (row.cohort, row.record)
        t_off = float(row.offset_sec)
        rec_end = float(rec_dur_map[key])
        if rec_end - t_off <= TOL:
            continue
        unknown = unknown_by_rec.get(key, [])
        runs = runs_by_rec.get(key, [])
        next_onsets = [a for a, _ in runs if a > t_off + TOL]
        next_on = next_onsets[0] if next_onsets else rec_end
        has_next_af = len(next_onsets) > 0

        unk_start = overlap_first_unknown(unknown, t_off, next_on)
        if unk_start is not None:
            # Censor at unknown start; do NOT count recording gap as transition
            reinitiated = False
            time_to_reinit = max(0.0, unk_start - t_off)
        else:
            reinitiated = bool(has_next_af)
            time_to_reinit = max(0.0, next_on - t_off)

        if time_to_reinit <= TOL:
            continue

        reinit_rows.append(
            dict(
                cohort=row.cohort,
                record=row.record,
                patient=row.patient,
                run_id=row.run_id,
                time_to_reinit_sec=time_to_reinit,
                reinitiated=reinitiated,
                reinit_15m=bool(reinitiated and time_to_reinit <= 900.0),
                reinit_60m=bool(reinitiated and time_to_reinit <= 3600.0),
                reinit_time_15m=min(time_to_reinit, 900.0),
                reinit_time_60m=min(time_to_reinit, 3600.0),
                terminates_to_confirmed_sinus=bool(row.terminates_to_confirmed_sinus),
                next_rhythm_class=row.next_rhythm_class,
                full_6h_preonset=bool(row.full_6h_preonset),
                preonset_burden_10=float(row.burden) * 10.0 if pd.notna(row.burden) else np.nan,
                preonset_density_10=float(row.density) * 10.0 if pd.notna(row.density) else np.nan,
                preonset_status=row.status,
                full_6h_preoffset=bool(row.full_6h_preoffset),
                preoffset_burden_10=float(row.preoffset_6h_burden) * 10.0 if pd.notna(row.preoffset_6h_burden) else np.nan,
                preoffset_density_10=float(row.preoffset_6h_density) * 10.0 if pd.notna(row.preoffset_6h_density) else np.nan,
                preoffset_status=row.preoffset_6h_status,
                exp_trans_30m=float(row.exp_trans_30m) if pd.notna(row.exp_trans_30m) else np.nan,
                exp_trans_60m=float(row.exp_trans_60m) if pd.notna(row.exp_trans_60m) else np.nan,
                prev_af_dur_log=float(np.log1p(row.dur_sec)),
            )
        )

    re_df = pd.DataFrame(reinit_rows)

    # Termination risk set (6-min landmark)
    df6 = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    df6["preonset_burden_10"] = df6["burden"] * 10.0
    df6["preonset_density_10"] = df6["density"] * 10.0
    df6["event_15m"] = df6["terminated"] & (df6["remaining_sec"] <= 900.0)
    df6["time_15m_sec"] = np.minimum(df6["remaining_sec"], 900.0)
    df6["event_sinus_all"] = df6["terminated"] & df6["terminates_to_confirmed_sinus"]

    results = []

    # A. Termination (AF -> nonAF)
    results.append(fit_cox_transition(df6, "remaining_sec", "terminated", ["preonset_burden_10", "preonset_density_10"], "AF_to_nonAF_overall", "frozen_preonset_6h"))
    results.append(fit_cox_transition(df6, "time_60m_sec", "event_60m", ["preonset_burden_10", "preonset_density_10"], "AF_to_nonAF_60m", "frozen_preonset_6h"))
    results.append(fit_cox_transition(df6, "time_15m_sec", "event_15m", ["preonset_burden_10", "preonset_density_10"], "AF_to_nonAF_15m", "frozen_preonset_6h"))
    results.append(fit_cox_transition(df6, "remaining_sec", "terminated", ["preonset_burden_10", "preonset_density_10", "exp_trans_60m"], "AF_to_nonAF_overall_Hawkes", "frozen_preonset_6h_plus_Hawkes"))
    # Cause-specific AF -> confirmed sinus (SHDB + LTAFDB)
    df6_sin = df6[df6["cohort"].isin(["SHDB", "LTAFDB"])].copy()
    results.append(fit_cox_transition(df6_sin, "remaining_sec", "event_sinus_all", ["preonset_burden_10", "preonset_density_10"], "AF_to_sinus_overall", "frozen_preonset_6h", "SHDB_LTAFDB"))

    # B. Reinitiation (nonAF -> AF): Frozen pre-onset vs Updated pre-offset
    re_frozen = re_df[re_df["full_6h_preonset"] & (re_df["preonset_status"] == "defined")].copy()
    re_updated = re_df[re_df["full_6h_preoffset"] & (re_df["preoffset_status"] == "defined")].copy()

    for label, sub, b_col, d_col in [
        ("frozen_preonset_6h", re_frozen, "preonset_burden_10", "preonset_density_10"),
        ("updated_preoffset_6h", re_updated, "preoffset_burden_10", "preoffset_density_10"),
    ]:
        results.append(fit_cox_transition(sub, "time_to_reinit_sec", "reinitiated", [b_col, d_col], "nonAF_to_AF_overall", label))
        results.append(fit_cox_transition(sub, "reinit_time_60m", "reinit_60m", [b_col, d_col], "nonAF_to_AF_60m", label))
        results.append(fit_cox_transition(sub, "reinit_time_15m", "reinit_15m", [b_col, d_col], "nonAF_to_AF_15m", label))
        # Adjust for preceding AF episode duration
        results.append(fit_cox_transition(sub, "time_to_reinit_sec", "reinitiated", [b_col, d_col, "prev_af_dur_log"], "nonAF_to_AF_overall_adjPrevDur", label))
        # Hawkes transition-memory comparator (frozen pre-onset has exp_trans_60m)
        if label == "frozen_preonset_6h":
            results.append(fit_cox_transition(sub, "time_to_reinit_sec", "reinitiated", [b_col, d_col, "exp_trans_60m"], "nonAF_to_AF_overall_Hawkes", f"{label}_plus_Hawkes"))
        # Distinguish return after confirmed sinus vs other non-AF (SHDB + LTAFDB)
        sub_sl = sub[sub["cohort"].isin(["SHDB", "LTAFDB"])]
        results.append(fit_cox_transition(sub_sl[sub_sl["terminates_to_confirmed_sinus"]], "time_to_reinit_sec", "reinitiated", [b_col, d_col], "sinus_to_AF_overall", label, "after_confirmed_sinus"))
        results.append(fit_cox_transition(sub_sl[~sub_sl["terminates_to_confirmed_sinus"]], "time_to_reinit_sec", "reinitiated", [b_col, d_col], "otherNonAF_to_AF_overall", label, "after_other_nonAF"))

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "alternating_transition_models.csv", index=False)

    print("=== Experiment 3: Termination vs Reinitiation ===")
    print(res_df[["transition", "exposure_spec", "subgroup", "n_episodes", "n_patients", "n_events", "density_hr_per_010", "ci_low", "ci_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
