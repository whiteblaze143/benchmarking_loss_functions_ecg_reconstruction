#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF Experiment 0: Feasibility & strictly past-only contextual feature construction."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-6


def main() -> None:
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes_all = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    ep_v1 = pd.read_parquet(V1_DIR / "density_af_episodes.parquet")
    df_ml = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)

    # Known intervals per (cohort, record)
    known_by_rec = {}
    for key, g in rhythms.groupby(["cohort", "record"]):
        g = g.sort_values("start_sec")
        known_by_rec[key] = list(
            g.loc[g["rhythm"] != "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)
        )

    # All episodes per patient (ordered chronologically by record + onset_sec)
    episodes_all["patient_uid"] = episodes_all["cohort"] + ":" + episodes_all["patient"]
    ep_v1_map = ep_v1.set_index("run_id")[["full_6h_preonset", "w6h_density", "w6h_burden", "w6h_status"]].to_dict("index")

    # Build strictly past-only patient summaries for every 6-min landmark episode in df_ml
    past_rows = []
    for r in df_ml.itertuples(index=False):
        pt = r.patient
        rec = r.record
        coh = r.cohort
        t_on = float(r.onset_sec)

        # Strictly prior episodes in the SAME recording before t_on (no future info, no cross-record leakage if unordered)
        rec_eps = episodes_all[(episodes_all["cohort"] == coh) & (episodes_all["record"] == rec)].sort_values("onset_sec")
        prior = rec_eps[rec_eps["offset_sec"] <= t_on + TOL]

        n_prior_all = len(prior)
        prior_complete = prior[~prior["boundary_censored_start"]]
        n_prior_comp = len(prior_complete)
        prior_af_sec = float(prior["dur_sec"].sum()) if n_prior_all else 0.0
        n_prior_term = int((~prior["boundary_censored_end"]).sum()) if n_prior_all else 0

        # Known observation exposure before t_on in this recording
        k_ivs = known_by_rec.get((coh, rec), [])
        known_obs_sec = sum(max(0.0, min(t_on, b) - a) for a, b in k_ivs if a < t_on)
        known_nonaf_sec = max(0.0, known_obs_sec - prior_af_sec)

        # Prior >=6-min episodes with defined 6h density
        prior_def_dens = []
        prior_def_burd = []
        for pr_id in prior_complete["run_id"]:
            meta = ep_v1_map.get(pr_id)
            if meta and meta["full_6h_preonset"] and meta["w6h_status"] == "defined":
                prior_def_dens.append(float(meta["w6h_density"]))
                prior_def_burd.append(float(meta["w6h_burden"]))

        # Also prior >=6-min episodes (even if 6h pre-onset wasn't full) for frailty exposure
        prior_ge6m = prior_complete[prior_complete["dur_sec"] > 360.0]
        n_prior_ge6m = len(prior_ge6m)
        n_prior_ge6m_term = int((~prior_ge6m["boundary_censored_end"]).sum()) if n_prior_ge6m else 0
        prior_ge6m_rem_sec = float((prior_ge6m["dur_sec"] - 360.0).sum()) if n_prior_ge6m else 0.0

        past_rows.append(
            dict(
                run_id=r.run_id,
                n_prior_complete_ep=n_prior_comp,
                n_prior_term_all=n_prior_term,
                n_prior_ge6m=n_prior_ge6m,
                n_prior_ge6m_term=n_prior_ge6m_term,
                prior_ge6m_rem_sec=prior_ge6m_rem_sec,
                n_prior_defined_dens=len(prior_def_dens),
                prior_known_obs_hours=known_obs_sec / 3600.0,
                prior_af_sec=prior_af_sec,
                prior_nonaf_sec=known_nonaf_sec,
                prior_mean_af_dur_sec=(prior_af_sec / n_prior_all) if n_prior_all > 0 else np.nan,
                prior_mean_nonaf_dur_sec=(known_nonaf_sec / max(n_prior_all, 1)) if known_obs_sec > 0 else np.nan,
                hist_term_rate_per_h=(n_prior_term / max(prior_af_sec / 3600.0, 1e-3)) if prior_af_sec > 0 else np.nan,
                hist_init_rate_per_h=(n_prior_comp / max(known_nonaf_sec / 3600.0, 1e-3)) if known_nonaf_sec > 0 else np.nan,
                hist_mean_density=(float(np.mean(prior_def_dens)) if prior_def_dens else np.nan),
                hist_mean_burden=(float(np.mean(prior_def_burd)) if prior_def_burd else np.nan),
            )
        )

    past_df = pd.DataFrame(past_rows)
    merged = df_ml.merge(past_df, on="run_id", how="left")
    merged.to_parquet(OUT_DIR / "personalized_episodes.parquet", index=False)

    # Feasibility audit table across prior episode count thresholds (0, 1, 2, 3, 5, 10)
    elig_rows = []
    for pop_name, sub in [("ALL_6min_landmark", merged), ("DEFINED_6h_density", merged[merged["w6h_status"] == "defined"])]:
        for k_min in [0, 1, 2, 3, 5, 10]:
            s = sub[sub["n_prior_complete_ep"] >= k_min]
            s_def = s[s["n_prior_defined_dens"] >= 1]
            elig_rows.append(
                dict(
                    population=pop_name,
                    min_prior_complete_episodes=k_min,
                    n_episodes=len(s),
                    n_patients=int(s["patient"].nunique()),
                    n_events_60m=int(s["event_60m"].sum()),
                    n_with_prior_defined_density=len(s_def),
                    n_patients_with_prior_defined_density=int(s_def["patient"].nunique()),
                    median_prior_obs_hours=float(s["prior_known_obs_hours"].median()) if len(s) else np.nan,
                    median_prior_af_min=float((s["prior_af_sec"] / 60.0).median()) if len(s) else np.nan,
                    median_prior_nonaf_min=float((s["prior_nonaf_sec"] / 60.0).median()) if len(s) else np.nan,
                )
            )
    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(OUT_DIR / "personalization_eligibility.csv", index=False)

    print("=== PERSIST-AF Experiment 0: Personalization Feasibility ===")
    print(elig_df.to_string(index=False))


if __name__ == "__main__":
    main()
