#!/home/mithunmanivannan/.venv/bin/python3
"""
V2.1 P1: Harmonization-Consistent State-Specific Transition Rates (raw, canonical
runs_g0, 30s bridging, 60s bridging — numerator & denominator from identical rhythm-state
representation) AND Patient-Weighted Endpoint Discordance (consistent weighting across
all thresholds, quantiles, time-to-reinitiation, and confirmed sinus recovery).
Outputs in experiments/density_af_transition_dynamics_v2_1/:
  - harmonized_transition_rates_v2_1.csv
  - endpoint_discordance_v2_1.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def build_state_clips_from_ri(g: pd.DataFrame, bridge_sec: float):
    """Build harmonized AF spell clips by bridging nonAF gaps <= bridge_sec (never bridging unknown)."""
    g = g.sort_values("start_sec").reset_index(drop=True)
    starts, ends, rhy = g["start_sec"].values, g["end_sec"].values, g["rhythm"].values
    af_idx = np.where(rhy == "AF")[0]
    if len(af_idx) == 0:
        return []
    runs = []
    cs, ce = float(starts[af_idx[0]]), float(ends[af_idx[0]])
    for k in range(1, len(af_idx)):
        pi, ni = int(af_idx[k - 1]), int(af_idx[k])
        if ("unknown" not in rhy[pi + 1 : ni]) and (starts[ni] - ends[pi] <= bridge_sec + 1e-9):
            ce = float(ends[ni])
        else:
            runs.append((cs, ce))
            cs, ce = float(starts[ni]), float(ends[ni])
    runs.append((cs, ce))
    return runs


def run_harmonized_rates(ri: pd.DataFrame, runs_g0: pd.DataFrame, p3: pd.DataFrame):
    print("--- Running P1 Harmonization-Consistent Transition Rates ---")
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    # Prebuild state clips under 4 semantics per (cohort, record)
    state_clips = {}
    for k, g in ri_by_rec.items():
        raw_af = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        g0_df = runs_by_rec.get(k, pd.DataFrame())
        g0_af = list(zip(g0_df["onset_sec"].values, g0_df["offset_sec"].values)) if len(g0_df) else []
        b30_af = build_state_clips_from_ri(g, 30.0)
        b60_af = build_state_clips_from_ri(g, 60.0)
        state_clips[k] = {
            "raw": raw_af,
            "canonical_runs_g0": g0_af,
            "bridge_30s": b30_af,
            "bridge_60s": b60_af,
        }

    rate_rows = []
    for sem in ["raw", "canonical_runs_g0", "bridge_30s", "bridge_60s"]:
        af_h_list, na_h_list, n_init_list, n_term_list = [], [], [], []
        max_cons_err = 0.0
        for _, r in p3.iterrows():
            k = (r["cohort"], r["record"])
            tL, t1 = float(r["onset_sec"]) + 360.0, float(r["onset_sec"]) + 360.0 + 21600.0
            clips = state_clips[k][sem]
            af_s = clip_sum(clips, tL, t1)
            na_s = max(0.0, 21600.0 - af_s)  # complete 6h window has 0 unknown!
            max_cons_err = max(max_cons_err, abs((af_s + na_s) - 21600.0))
            af_h_list.append(af_s / 3600.0)
            na_h_list.append(na_s / 3600.0)
            # Transitions strictly inside (tL, t1) under identical clips
            n_init = sum(1 for (a, b) in clips if tL < a < t1)
            n_term = sum(1 for (a, b) in clips if tL < b < t1)
            n_init_list.append(n_init)
            n_term_list.append(n_term)

        d = p3.copy().reset_index(drop=True)
        d["af_h"] = af_h_list
        d["na_h"] = na_h_list
        d["n_init"] = n_init_list
        d["n_term"] = n_term_list

        for tr_name, cnt_c, exp_c in [("initiation", "n_init", "na_h"), ("termination", "n_term", "af_h")]:
            sub = d[d[exp_c] > 1e-6].copy().reset_index(drop=True)
            n_excl = int((d[exp_c] <= 1e-6).sum())
            pt = sub.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
            sub["D_W"] = (sub["w6h_density"] - pt["w6h_density"]) * 10.0
            sub["D_B"] = pt["w6h_density"] * 10.0
            sub["B_W"] = (sub["w6h_burden"] - pt["w6h_burden"]) * 10.0
            sub["B_B"] = pt["w6h_burden"] * 10.0
            cd = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
            X = pd.concat([pd.Series(1.0, index=sub.index), sub[["D_W", "D_B", "B_W", "B_B"]], cd], axis=1).values
            off_v = np.log(sub[exp_c].values)
            gp = sm.GLM(sub[cnt_c].values, X, family=sm.families.Poisson(), offset=off_v).fit(
                cov_type="cluster", cov_kwds={"groups": sub["patient"].values}
            )
            gnb = sm.GLM(sub[cnt_c].values, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=off_v).fit(
                cov_type="cluster", cov_kwds={"groups": sub["patient"].values}
            )
            rate_rows.append({
                "semantics": sem, "transition": tr_name,
                "n_ep": len(sub), "n_zero_exp_excl": n_excl, "n_pt": int(sub["patient"].nunique()),
                "total_events": int(sub[cnt_c].sum()), "max_state_conservation_err_s": max_cons_err,
                "irr_W_poisson": float(np.exp(gp.params[1])), "p_W_poisson": float(gp.pvalues[1]),
                "irr_B_poisson": float(np.exp(gp.params[2])), "p_B_poisson": float(gp.pvalues[2]),
                "irr_W_negbin": float(np.exp(gnb.params[1])), "p_W_negbin": float(gnb.pvalues[1]),
                "irr_B_negbin": float(np.exp(gnb.params[2])), "p_B_negbin": float(gnb.pvalues[2]),
            })
    pd.DataFrame(rate_rows).to_csv(OUT_DIR / "harmonized_transition_rates_v2_1.csv", index=False)
    print(pd.DataFrame(rate_rows)[["semantics", "transition", "n_ep", "n_zero_exp_excl", "total_events", "irr_W_poisson", "p_W_poisson", "irr_B_poisson", "p_B_poisson"]].to_string(index=False))


def run_patient_weighted_discordance(p2: pd.DataFrame, off_df: pd.DataFrame):
    print("\n--- Running P1 Patient-Weighted Endpoint Discordance ---")
    p2 = p2.copy()
    p2["early"] = p2["first_term_within_1h"].astype(bool)
    p2["high_25"] = (p2["future_af_min_6h"] >= 90.0).astype(float)
    p2["high_50"] = (p2["future_af_min_6h"] >= 180.0).astype(float)
    p2["high_75"] = (p2["future_af_min_6h"] >= 270.0).astype(float)

    # Merge time_to_reinit and durable_sinus_60m from offset manifest where applicable
    off_map = off_df.set_index(["cohort", "record", "run_id"])[["time_to_reinit_sec", "durable_nonaf_60m", "durable_sinus_60m"]].to_dict("index")
    reinit_min, dur_na, dur_sin = [], [], []
    for _, r in p2.iterrows():
        om = off_map.get((r["cohort"], r["record"], r["run_id"]))
        if om:
            reinit_min.append(float(om["time_to_reinit_sec"]) / 60.0)
            dur_na.append(float(om["durable_nonaf_60m"]))
            dur_sin.append(float(om["durable_sinus_60m"]) if r["cohort"] in ("SHDB", "LTAFDB") else np.nan)
        else:
            reinit_min.append(np.nan); dur_na.append(np.nan); dur_sin.append(np.nan)
    p2["time_to_reinit_min"] = reinit_min
    p2["durable_nonaf_60m"] = dur_na
    p2["durable_sinus_60m"] = dur_sin

    # Non-overlapping P4
    keep_nonov = []
    for (_, _), g in p2.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        le = -1.0
        for idx, r in gs.iterrows():
            tL = float(r["onset_sec"]) + 360.0
            if tL >= le - 1e-6:
                keep_nonov.append(idx)
                le = tL + 21600.0
    p4 = p2.loc[keep_nonov].copy()

    early = p2[p2["early"]].copy()
    top3 = early["patient"].value_counts().head(3).index.tolist()

    def summarize_weighted(df_in: pd.DataFrame, mode: str, label: str):
        if mode == "equal_patient":
            # Patient-level averages first, then average across patients
            g = df_in.groupby("patient")
            vals = {
                "p_25pct": float(g["high_25"].mean().mean()),
                "p_50pct": float(g["high_50"].mean().mean()),
                "p_75pct": float(g["high_75"].mean().mean()),
                "mean_fut_af_min": float(g["future_af_min_6h"].mean().mean()),
                "median_fut_af_min": float(g["future_af_min_6h"].median().median()),
                "q25_fut_af_min": float(g["future_af_min_6h"].mean().quantile(0.25)),
                "q75_fut_af_min": float(g["future_af_min_6h"].mean().quantile(0.75)),
                "median_reinit_min": float(g["time_to_reinit_min"].median().median()),
                "p_durable_nonaf_60m": float(g["durable_nonaf_60m"].mean().mean()),
                "p_durable_sinus_60m_shdb_ltaf": float(df_in[df_in["cohort"].isin(["SHDB", "LTAFDB"])].groupby("patient")["durable_sinus_60m"].mean().mean()) if df_in["cohort"].isin(["SHDB", "LTAFDB"]).any() else np.nan,
            }
        else:
            vals = {
                "p_25pct": float(df_in["high_25"].mean()),
                "p_50pct": float(df_in["high_50"].mean()),
                "p_75pct": float(df_in["high_75"].mean()),
                "mean_fut_af_min": float(df_in["future_af_min_6h"].mean()),
                "median_fut_af_min": float(df_in["future_af_min_6h"].median()),
                "q25_fut_af_min": float(df_in["future_af_min_6h"].quantile(0.25)),
                "q75_fut_af_min": float(df_in["future_af_min_6h"].quantile(0.75)),
                "median_reinit_min": float(df_in["time_to_reinit_min"].median()),
                "p_durable_nonaf_60m": float(df_in["durable_nonaf_60m"].mean()),
                "p_durable_sinus_60m_shdb_ltaf": float(df_in.loc[df_in["cohort"].isin(["SHDB", "LTAFDB"]), "durable_sinus_60m"].mean()) if df_in["cohort"].isin(["SHDB", "LTAFDB"]).any() else np.nan,
            }
        return {"estimand": label, "weighting": mode, "n_ep": len(df_in), "n_pt": int(df_in["patient"].nunique()), **vals}

    disc_rows = [
        summarize_weighted(early, "equal_patient", "EarlyTerm_EqualPatient_Principal"),
        summarize_weighted(early, "episode_weighted", "EarlyTerm_EpisodeWeighted"),
        summarize_weighted(early.sort_values("onset_sec").groupby("patient").first().reset_index(), "episode_weighted", "EarlyTerm_OnePerPatient"),
        summarize_weighted(p4[p4["early"]], "episode_weighted", "EarlyTerm_NonOverlapping_P4"),
        summarize_weighted(early[early["cohort"] == "IRIDIA"], "equal_patient", "EarlyTerm_IRIDIA_EqPt"),
        summarize_weighted(early[early["cohort"] == "SHDB"], "equal_patient", "EarlyTerm_SHDB_EqPt"),
        summarize_weighted(early[early["cohort"] == "LTAFDB"], "equal_patient", "EarlyTerm_LTAFDB_EqPt"),
        summarize_weighted(early[early["cohort"] != "LTAFDB"], "equal_patient", "EarlyTerm_ExclLTAFDB_EqPt"),
        summarize_weighted(early[~early["patient"].isin(top3)], "equal_patient", "EarlyTerm_ExclTop3_EqPt"),
        summarize_weighted(p2[~p2["early"]], "equal_patient", "LaterOrNoTerm_EqualPatient"),
    ]
    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv(OUT_DIR / "endpoint_discordance_v2_1.csv", index=False)
    print(disc_df[["estimand", "n_ep", "n_pt", "p_25pct", "p_50pct", "p_75pct", "mean_fut_af_min", "p_durable_nonaf_60m", "p_durable_sinus_60m_shdb_ltaf"]].to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")
    off_df = pd.read_parquet(CE_DIR / "durable_recovery_manifest.parquet")

    p2 = exp_df[exp_df["active_af_at_landmark"] & exp_df["complete_6h"]].copy().reset_index(drop=True)
    p3 = p2[p2["w6h_density"].notna()].copy().reset_index(drop=True)

    run_harmonized_rates(ri, runs_g0, p3)
    run_patient_weighted_discordance(p2, off_df)


if __name__ == "__main__":
    main()
