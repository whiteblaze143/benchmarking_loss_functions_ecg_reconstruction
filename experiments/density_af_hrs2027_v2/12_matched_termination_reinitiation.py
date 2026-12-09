#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 12: Matched termination and reinitiation analysis on identical >=6-min index episodes."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
TOL = 1e-6


def overlap_first_unknown(unknown: list[tuple[float, float]], t_start: float, t_end: float) -> float | None:
    earliest = None
    for a, b in unknown:
        if b > t_start + TOL and a < t_end - TOL:
            cand = max(t_start, a)
            if earliest is None or cand < earliest:
                earliest = cand
    return earliest


def fit_cph(df: pd.DataFrame, dur: str, ev: str, cols: list[str], strata: list[str], w_col: str | None = None) -> CoxPHFitter:
    use = [dur, ev, "patient"] + list(set(cols + strata + ([w_col] if w_col else [])))
    cph = CoxPHFitter(penalizer=1e-3)
    cph.fit(df[use].dropna().reset_index(drop=True), duration_col=dur, event_col=ev, strata=strata, weights_col=w_col, cluster_col="patient", robust=True)
    return cph


def main() -> None:
    recordings = pd.read_parquet(FROZEN / "stage1" / "beat_summary.parquet")
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes_raw = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    ep_df = pd.read_parquet(V1_DIR / "density_af_episodes.parquet")
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")

    rec_dur_map = recordings.set_index(["cohort", "record"])["record_dur_sec"].to_dict()
    unk_by_rec = {
        k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None))
        for k, g in rhythms.groupby(["cohort", "record"])
    }
    runs_by_rec = {
        k: list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float)))
        for k, g in episodes_raw.groupby(["cohort", "record"])
    }

    # Matched index population: 6-min landmarked episodes with defined 6h pre-onset density (n=452)
    df6 = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    df6["burden_10"] = df6["burden"] * 10.0
    df6["density_10"] = df6["density"] * 10.0

    # Merge preoffset & rhythm semantics from ep_df
    ep_meta = ep_df[["run_id", "preoffset_6h_burden", "preoffset_6h_density", "preoffset_6h_status", "full_6h_preoffset", "next_rhythm_class"]].copy()
    df6 = df6.merge(ep_meta, on="run_id", how="left", suffixes=("", "_ep"))

    # Build matched post-termination reinitiation outcomes for the terminated subset
    re_rows = []
    for r in df6.itertuples(index=False):
        if not r.terminated:
            continue
        key = (r.cohort, r.record)
        t_off = float(r.offset_sec)
        rec_end = float(rec_dur_map[key])
        if rec_end - t_off <= TOL:
            continue
        unk = unk_by_rec.get(key, [])
        runs = runs_by_rec.get(key, [])
        next_onsets = [a for a, _ in runs if a > t_off + TOL]
        next_on = next_onsets[0] if next_onsets else rec_end
        has_next = len(next_onsets) > 0
        unk_s = overlap_first_unknown(unk, t_off, next_on)
        if unk_s is not None:
            reinit = False
            t_re = max(0.0, unk_s - t_off)
        else:
            reinit = bool(has_next)
            t_re = max(0.0, next_on - t_off)
        if t_re <= TOL:
            continue

        ncls = str(r.next_rhythm_class)
        if ncls in ("CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA"):
            sem = "confirmed_sinus"
        elif ncls in ("ORGANIZED_ATRIAL", "VENTRICULAR_OR_ECTOPIC"):
            sem = "specified_alternative_rhythm"
        elif ncls == "IRIDIA_NON_AF_UNSPECIFIED":
            sem = "unspecified_non_af"
        else:
            sem = "unknown"

        re_rows.append(
            dict(
                run_id=r.run_id, cohort=r.cohort, patient=r.patient,
                time_to_reinit_sec=t_re, reinitiated=reinit,
                reinit_60m=bool(reinit and t_re <= 3600.0), time_60m=min(t_re, 3600.0),
                burden_10=r.burden_10, density_10=r.density_10,
                preoffset_burden_10=float(r.preoffset_6h_burden) * 10.0 if pd.notna(r.preoffset_6h_burden) else np.nan,
                preoffset_density_10=float(r.preoffset_6h_density) * 10.0 if pd.notna(r.preoffset_6h_density) else np.nan,
                preoffset_defined=(r.preoffset_6h_status == "defined"),
                semantic_rhythm=sem,
                index_dur_log=float(np.log1p(r.dur_sec)),
            )
        )
    re_df = pd.DataFrame(re_rows)

    results = []
    # 1. Matched Termination (n=452)
    cph_t = fit_cph(df6, "remaining_sec", "terminated", ["burden_10", "density_10"], ["cohort"])
    bt, set_, ci_t = float(cph_t.params_["density_10"]), float(cph_t.standard_errors_["density_10"]), cph_t.confidence_intervals_.loc["density_10"]
    results.append(dict(
        model="Matched_Termination_AF_to_nonAF", exposure="frozen_preonset_6h", subgroup="ALL_ge6m",
        n_episodes=len(df6), n_patients=int(df6["patient"].nunique()), n_events=int(df6["terminated"].sum()),
        beta=bt, se=set_, hr_per_010=float(np.exp(bt)), ci_low=float(np.exp(ci_t.iloc[0])), ci_high=float(np.exp(ci_t.iloc[1])),
        p_value=float(cph_t.summary.loc["density_10", "p"]),
    ))

    # 2. Matched Reinitiation (Frozen pre-onset, Updated pre-offset, and by semantic rhythm)
    for exp_lbl, b_c, d_c, sub_df in [
        ("frozen_preonset_6h", "burden_10", "density_10", re_df),
        ("updated_preoffset_6h", "preoffset_burden_10", "preoffset_density_10", re_df[re_df["preoffset_defined"]].copy()),
    ]:
        for sg_lbl, sg_df in [
            ("ALL_ge6m_terminated", sub_df),
            ("after_confirmed_sinus", sub_df[sub_df["semantic_rhythm"] == "confirmed_sinus"]),
            ("after_unspecified_nonAF_IRIDIA", sub_df[sub_df["semantic_rhythm"] == "unspecified_non_af"]),
            ("after_specified_alt_rhythm", sub_df[sub_df["semantic_rhythm"] == "specified_alternative_rhythm"]),
        ]:
            if len(sg_df) < 15 or sg_df["reinitiated"].sum() < 8:
                continue
            cph_r = fit_cph(sg_df, "time_to_reinit_sec", "reinitiated", [b_c, d_c], ["cohort"])
            br, ser, cir = float(cph_r.params_[d_c]), float(cph_r.standard_errors_[d_c]), cph_r.confidence_intervals_.loc[d_c]
            results.append(dict(
                model="Matched_Reinitiation_nonAF_to_AF", exposure=exp_lbl, subgroup=sg_lbl,
                n_episodes=len(sg_df), n_patients=int(sg_df["patient"].nunique()), n_events=int(sg_df["reinitiated"].sum()),
                beta=br, se=ser, hr_per_010=float(np.exp(br)), ci_low=float(np.exp(cir.iloc[0])), ci_high=float(np.exp(cir.iloc[1])),
                p_value=float(cph_r.summary.loc[d_c, "p"]),
            ))

    # 3. Joint Stratified Alternating Recurrent Event Model (Wang-Schaubel style)
    # Stack termination + reinitiation with transition-type-specific strata & interactions to test beta_term - beta_reinit
    t_stack = df6[["cohort", "patient", "remaining_sec", "terminated", "burden_10", "density_10"]].rename(
        columns={"remaining_sec": "time", "terminated": "event"}
    ).copy()
    t_stack["is_reinit"] = 0.0
    r_stack = re_df[["cohort", "patient", "time_to_reinit_sec", "reinitiated", "burden_10", "density_10"]].rename(
        columns={"time_to_reinit_sec": "time", "reinitiated": "event"}
    ).copy()
    r_stack["is_reinit"] = 1.0
    joint = pd.concat([t_stack, r_stack], ignore_index=True)
    joint["strata_key"] = joint["cohort"] + "_" + joint["is_reinit"].astype(int).astype(str)
    joint["b_reinit"] = joint["burden_10"] * joint["is_reinit"]
    joint["d_reinit_diff"] = joint["density_10"] * joint["is_reinit"]  # directly estimates beta_reinit - beta_term!

    cph_j = fit_cph(joint, "time", "event", ["burden_10", "b_reinit", "density_10", "d_reinit_diff"], ["strata_key"])
    diff_est = float(cph_j.params_["d_reinit_diff"])
    diff_se = float(cph_j.standard_errors_["d_reinit_diff"])
    diff_p = float(cph_j.summary.loc["d_reinit_diff", "p"])

    # Also 1,000 patient-cluster bootstrap for (beta_reinit - beta_term)
    rng = np.random.default_rng(SEED)
    patients = df6["patient"].unique()
    pt_t = {p: np.where(t_stack["patient"].to_numpy() == p)[0] for p in patients}
    pt_r = {p: np.where(r_stack["patient"].to_numpy() == p)[0] for p in patients}
    boot_diffs = []
    for _ in range(N_BOOT):
        s_pts = rng.choice(patients, size=len(patients), replace=True)
        idx_t = np.concatenate([pt_t[p] for p in s_pts])
        idx_r = np.concatenate([pt_r[p] for p in s_pts])
        try:
            ct = CoxPHFitter(penalizer=1e-3).fit(t_stack.iloc[idx_t][["time", "event", "cohort", "burden_10", "density_10"]], duration_col="time", event_col="event", strata=["cohort"])
            cr = CoxPHFitter(penalizer=1e-3).fit(r_stack.iloc[idx_r][["time", "event", "cohort", "burden_10", "density_10"]], duration_col="time", event_col="event", strata=["cohort"])
            boot_diffs.append(float(cr.params_["density_10"] - ct.params_["density_10"]))
        except Exception:
            continue

    results.append(dict(
        model="Joint_Alternating_Difference_Test", exposure="frozen_preonset_6h", subgroup="beta_reinit_minus_beta_term",
        n_episodes=len(joint), n_patients=int(joint["patient"].nunique()), n_events=int(joint["event"].sum()),
        beta=diff_est, se=diff_se, hr_per_010=float(np.exp(diff_est)),
        ci_low=float(np.exp(np.percentile(boot_diffs, 2.5))), ci_high=float(np.exp(np.percentile(boot_diffs, 97.5))),
        p_value=diff_p,
    ))

    res_df = pd.DataFrame(results)
    res_df.to_csv(V2_DIR / "matched_termination_reinitiation_models.csv", index=False)

    print("=== Experiment 12: Matched Termination vs Reinitiation (>=6-min Index Episodes) ===")
    print(res_df[["model", "exposure", "subgroup", "n_episodes", "n_patients", "n_events", "hr_per_010", "ci_low", "ci_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
