#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Step 1:
Reconstruct full-history prior episode boundary validity, untruncated confirmed
non-AF recovery intervals, SHDB clinical metadata completeness, collinearity/VIFs,
and density-saturation (n_runs == 1, density == 1.0) audit across all 734 episodes.
Saves enriched manifest strictly outside Git under spitaler_aligned_local/.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
RES = SPIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
ZLOCAL = ZDIR / "viability_audit_local"
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"
RES.mkdir(parents=True, exist_ok=True)
SPIT_LOCAL.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXT / "scripts"))
_m02_ext = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02_ext.build_holter_harmonized_intervals


def collapse_adjacent_intervals(g_raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse immediately adjacent identical-rhythm segments cleanly."""
    g_raw = g_raw.sort_values("start_sec").reset_index(drop=True)
    merged = []
    for _, r in g_raw.iterrows():
        s_v, e_v, rhy_v = float(r["start_sec"]), float(r["end_sec"]), str(r["rhythm"])
        if merged and merged[-1]["rhythm"] == rhy_v and abs(s_v - merged[-1]["end_sec"]) <= 1e-5:
            merged[-1]["end_sec"] = max(merged[-1]["end_sec"], e_v)
            merged[-1]["dur_sec"] = merged[-1]["end_sec"] - merged[-1]["start_sec"]
        else:
            merged.append({"start_sec": s_v, "end_sec": e_v, "dur_sec": e_v - s_v, "rhythm": rhy_v})
    return pd.DataFrame(merged)


def clip_rhythm_durations(g: pd.DataFrame, t_a: float, t_b: float) -> tuple[float, float, float]:
    """Return (AF_sec, nonAF_sec, unknown_sec) over [t_a, t_b)."""
    if t_b <= t_a + 1e-9:
        return 0.0, 0.0, 0.0
    s = np.maximum(g["start_sec"].to_numpy(float), t_a)
    e = np.minimum(g["end_sec"].to_numpy(float), t_b)
    m = e > s + 1e-9
    if not np.any(m):
        return 0.0, 0.0, float(t_b - t_a)
    d = e[m] - s[m]
    rhy = g["rhythm"].to_numpy()[m]
    return float(d[rhy == "AF"].sum()), float(d[rhy == "nonAF"].sum()), float(d[rhy == "unknown"].sum())


def extract_full_af_runs(g: pd.DataFrame) -> list[dict]:
    """Extract canonical AF runs with boundary rhythm classifications (START/BOUNDARY_END/nonAF/unknown)."""
    runs = []
    for idx_r in range(len(g)):
        if g.loc[idx_r, "rhythm"] != "AF":
            continue
        s_cur = float(g.loc[idx_r, "start_sec"])
        e_cur = float(g.loc[idx_r, "end_sec"])
        pre_r = str(g.loc[idx_r - 1, "rhythm"]) if idx_r > 0 else "START"
        post_r = str(g.loc[idx_r + 1, "rhythm"]) if idx_r + 1 < len(g) else "BOUNDARY_END"
        runs.append({
            "onset_sec": s_cur,
            "offset_sec": e_cur,
            "dur_sec": e_cur - s_cur,
            "pre_rhythm": pre_r,
            "post_rhythm": post_r,
        })
    return runs


def compute_vif(X: pd.DataFrame) -> dict[str, float]:
    out = {}
    Xc = X.dropna()
    cols = list(Xc.columns)
    M = Xc.to_numpy(dtype=float)
    for j, col in enumerate(cols):
        y = M[:, j]
        Xo = np.column_stack([np.ones(len(M)), np.delete(M, j, axis=1)])
        beta, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        yhat = Xo @ beta
        sst = float(np.sum((y - y.mean()) ** 2))
        sse = float(np.sum((y - yhat) ** 2))
        r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
        out[col] = float(1.0 / max(1.0 - r2, 1e-6))
    return out


def main():
    print("Step 1: Reconstructing full-history boundary validity & clinical metadata...", flush=True)
    man4 = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    man3 = pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet")

    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat(
        [ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]],
        ignore_index=True,
    )

    rec_cache = {}
    for (coh, pt, rec), g_raw in iv_four.groupby(["cohort", "patient", "record"], sort=False):
        g = collapse_adjacent_intervals(g_raw)
        rec_start = float(g["start_sec"].min())
        rec_end = float(g["end_sec"].max())
        af_runs = extract_full_af_runs(g)
        rec_cache[(coh, rec)] = (g, rec_start, rec_end, af_runs)

    # Merge SHDB clinical metadata strictly for SHDB without cross-cohort imputation
    sh_meta_cols = ["f8_age", "f8_sex", "f8_lad_mm", "f8_lvef_pct"]
    sh_src = man3[man3["cohort"] == "SHDB"][["cohort", "record", "onset_sec"] + sh_meta_cols].copy()
    # Map by (cohort, record, round(onset_sec, 3)) cleanly
    sh_src["onset_key"] = np.round(sh_src["onset_sec"].to_numpy(float), 3)
    sh_src = sh_src.drop_duplicates(subset=["cohort", "record", "onset_key"])

    man4["onset_key"] = np.round(man4["onset_sec"].to_numpy(float), 3)
    enriched = man4.merge(
        sh_src[["cohort", "record", "onset_key"] + sh_meta_cols],
        on=["cohort", "record", "onset_key"],
        how="left",
    ).drop(columns=["onset_key"])

    # Also build causal boundary & recovery columns per episode
    extra_rows = []
    for idx, row in enriched.iterrows():
        key = (row["cohort"], row["record"])
        g, rec_start, rec_end, af_runs = rec_cache[key]
        t0 = float(row["onset_sec"])
        prior_runs = [r for r in af_runs if r["offset_sec"] <= t0 + 1e-5]

        obs_hist_len = t0 - rec_start
        hist_af_s, hist_nonaf_s, hist_unk_s = clip_rhythm_durations(g, rec_start, t0)
        n_hist_runs = len(prior_runs)
        longest_hist_af = max((r["dur_sec"] for r in prior_runs), default=np.nan)
        longest_hist_share_full = (longest_hist_af / hist_af_s) if (hist_af_s > 1e-9 and np.isfinite(longest_hist_af)) else np.nan

        if prior_runs:
            prev = prior_runs[-1]
            p_on_known = (prev["pre_rhythm"] == "nonAF")
            p_off_known = (prev["post_rhythm"] == "nonAF")
            p_comp = bool(p_on_known and p_off_known)
            p_dur_any = float(prev["dur_sec"])
            p_dur_comp = p_dur_any if p_comp else np.nan
            p_pre_r = prev["pre_rhythm"]
            p_post_r = prev["post_rhythm"]
            _, iv_nonaf, iv_unk = clip_rhythm_durations(g, float(prev["offset_sec"]), t0)
            iv_elap = float(t0 - prev["offset_sec"])
            iv_pure_nonaf = bool(p_off_known and iv_unk <= 1e-6)
        else:
            p_on_known = False
            p_off_known = False
            p_comp = False
            p_dur_any = np.nan
            p_dur_comp = np.nan
            p_pre_r = "NONE"
            p_post_r = "NONE"
            iv_nonaf = np.nan
            iv_unk = np.nan
            iv_elap = np.nan
            iv_pure_nonaf = False

        # Confirmed prior termination recency across full causally available history [rec_start, t0]
        conf_runs = [r for r in prior_runs if r["post_rhythm"] == "nonAF"]
        if conf_runs:
            last_conf = conf_runs[-1]
            rec_conf_full = float(t0 - last_conf["offset_sec"])
            _, rec_conf_nonaf_only, rec_conf_unk = clip_rhythm_durations(g, float(last_conf["offset_sec"]), t0)
            has_conf_term = True
        else:
            rec_conf_full = np.nan
            rec_conf_nonaf_only = np.nan
            rec_conf_unk = np.nan
            has_conf_term = False

        # Classify boundary status of immediately preceding AF run
        if not prior_runs:
            b_cat = "no_prior_af"
        elif p_on_known and p_off_known:
            b_cat = "complete_both_known"
        elif (not p_on_known) and p_off_known:
            b_cat = f"left_censored_onset_{p_pre_r}"
        elif p_on_known and (not p_off_known):
            b_cat = f"right_censored_offset_{p_post_r}"
        else:
            b_cat = "both_boundaries_censored"

        extra_rows.append({
            "obs_hist_len_sec": obs_hist_len,
            "hist_known_af_sec_full": hist_af_s,
            "hist_known_nonaf_sec_full": hist_nonaf_s,
            "hist_unknown_sec_full": hist_unk_s,
            "n_hist_af_runs_full": n_hist_runs,
            "longest_hist_af_sec_full": longest_hist_af,
            "longest_hist_share_full": longest_hist_share_full,
            "prior_onset_known": p_on_known,
            "prior_offset_known": p_off_known,
            "prior_dur_complete_flag": p_comp,
            "prior_dur_any_sec": p_dur_any,
            "prior_dur_complete_sec": p_dur_comp,
            "prior_pre_rhythm": p_pre_r,
            "prior_post_rhythm": p_post_r,
            "prior_boundary_category": b_cat,
            "intervening_elapsed_sec": iv_elap,
            "intervening_nonaf_sec": iv_nonaf,
            "intervening_unknown_sec": iv_unk,
            "intervening_pure_nonaf_flag": iv_pure_nonaf,
            "has_confirmed_prior_term": has_conf_term,
            "recency_confirmed_full_sec": rec_conf_full,
            "recency_confirmed_nonaf_sec": rec_conf_nonaf_only,
            "recency_confirmed_unk_sec": rec_conf_unk,
            "w6h_recency_was_6h_imputed": bool(np.isnan(row["w6h_recency_sec"])),
            "density_saturated_single_run": bool((row["w6h_runs"] == 1) and pd.notna(row["w6h_density"]) and (row["w6h_density"] >= 1.0 - 1e-6)),
        })

    ext_df = pd.DataFrame(extra_rows, index=enriched.index)
    enriched = pd.concat([enriched, ext_df], axis=1)

    # Assert exact parity with existing exact_last_af_dur_sec where both present
    m_both = enriched["exact_last_af_dur_sec"].notna() & enriched["prior_dur_any_sec"].notna()
    assert np.max(np.abs(enriched.loc[m_both, "exact_last_af_dur_sec"] - enriched.loc[m_both, "prior_dur_any_sec"])) <= 1e-4

    # Save enriched manifest outside Git
    enriched.to_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet", index=False)

    # 1. Covariate availability & summary audit (4-cohort pooled, 3-cohort no Zenodo, per cohort)
    audit_vars = [
        "dur_sec", "prior_dur_any_sec", "prior_dur_complete_sec",
        "recency_confirmed_full_sec", "w6h_recency_sec", "w6h_runs",
        "w6h_longest_share", "w6h_burden", "w6h_density",
        "f4_n_prior_resolved_60m", "obs_hist_len_sec",
        "f8_age", "f8_sex", "f8_lad_mm", "f8_lvef_pct",
    ]
    cov_rows = []
    subsets = [("4Cohort_Pooled", enriched), ("3Cohort_NoZenodo", enriched[enriched["cohort"] != "ZENODO"])]
    for c in sorted(enriched["cohort"].unique()):
        subsets.append((c, enriched[enriched["cohort"] == c]))

    for sname, df_s in subsets:
        for v in audit_vars:
            ser = df_s[v]
            nn = ser.dropna()
            is_num = pd.api.types.is_numeric_dtype(nn)
            cov_rows.append({
                "subset": sname,
                "covariate": v,
                "n_total_episodes": len(df_s),
                "n_nonnull_episodes": int(len(nn)),
                "pct_complete": 100.0 * len(nn) / len(df_s),
                "n_nonnull_patients": int(df_s.loc[ser.notna(), "patient_id"].nunique()),
                "median": float(nn.median()) if (is_num and len(nn) > 0) else np.nan,
                "q25": float(nn.quantile(0.25)) if (is_num and len(nn) > 0) else np.nan,
                "q75": float(nn.quantile(0.75)) if (is_num and len(nn) > 0) else np.nan,
                "min": float(nn.min()) if (is_num and len(nn) > 0) else np.nan,
                "max": float(nn.max()) if (is_num and len(nn) > 0) else np.nan,
            })
    pd.DataFrame(cov_rows).to_csv(RES / "covariate_availability_audit.csv", index=False)

    # 2. Prior episode boundary validity breakdown + recency discrepancy
    bnd_rows = []
    for sname, df_s in subsets:
        vc = df_s["prior_boundary_category"].value_counts()
        for cat, cnt in vc.items():
            bnd_rows.append({
                "subset": sname,
                "metric": f"boundary::{cat}",
                "n_episodes": int(cnt),
                "pct_of_subset": 100.0 * cnt / len(df_s),
                "n_patients": int(df_s.loc[df_s["prior_boundary_category"] == cat, "patient_id"].nunique()),
            })
        # Also summarize 6h-imputed recency vs full confirmed prior termination recency
        n_6h_imp = int(df_s["w6h_recency_was_6h_imputed"].sum())
        n_conf_gt6h = int((df_s["has_confirmed_prior_term"] & (df_s["recency_confirmed_full_sec"] > 21600.0)).sum())
        n_iv_unk = int((df_s["intervening_unknown_sec"].fillna(0.0) > 1e-6).sum())
        for mlbl, cnt, mask in [
            ("recency::w6h_imputed_no_af_in_6h", n_6h_imp, df_s["w6h_recency_was_6h_imputed"]),
            ("recency::confirmed_term_gt_6h_ago", n_conf_gt6h, df_s["has_confirmed_prior_term"] & (df_s["recency_confirmed_full_sec"] > 21600.0)),
            ("recovery::has_intervening_unknown_gap", n_iv_unk, df_s["intervening_unknown_sec"].fillna(0.0) > 1e-6),
        ]:
            bnd_rows.append({
                "subset": sname, "metric": mlbl, "n_episodes": cnt,
                "pct_of_subset": 100.0 * cnt / len(df_s),
                "n_patients": int(df_s.loc[mask, "patient_id"].nunique()),
            })
    pd.DataFrame(bnd_rows).to_csv(RES / "prior_episode_boundary_validity.csv", index=False)

    # 3. Collinearity, VIF & density saturation
    col_rows = []
    for sname, df_s in [("4Cohort_Pooled", enriched), ("3Cohort_NoZenodo", enriched[enriched["cohort"] != "ZENODO"])]:
        sub_d = df_s[df_s["w6h_density"].notna()].copy()
        n_def = len(sub_d)
        n_sat = int(sub_d["density_saturated_single_run"].sum())
        n_d1 = int((sub_d["w6h_density"] >= 1.0 - 1e-6).sum())
        sub_d["log_prev_dur_any"] = np.log1p(sub_d["prior_dur_any_sec"])
        sub_d["log_rec_full"] = np.log1p(sub_d["recency_confirmed_full_sec"])
        feats = ["w6h_burden", "w6h_density", "w6h_log_runs", "w6h_longest_share_fill", "log_prev_dur_any", "log_rec_full"]
        sub_cc = sub_d[feats].dropna()
        vifs = compute_vif(sub_cc)
        for i, f1 in enumerate(feats):
            for f2 in feats[i + 1:]:
                rp, pp = stats.pearsonr(sub_cc[f1], sub_cc[f2])
                rs, ps = stats.spearmanr(sub_cc[f1], sub_cc[f2])
                col_rows.append({
                    "subset": sname, "analysis_type": "correlation_pair",
                    "var1": f1, "var2": f2, "n_complete": len(sub_cc),
                    "pearson_r": float(rp), "pearson_p": float(pp),
                    "spearman_rho": float(rs), "spearman_p": float(ps),
                    "vif_var1": vifs[f1], "pct_density_single_run_eq1": 100.0 * n_sat / n_def,
                    "pct_density_eq1": 100.0 * n_d1 / n_def,
                })
        for f1 in feats:
            col_rows.append({
                "subset": sname, "analysis_type": "vif_summary",
                "var1": f1, "var2": "", "n_complete": len(sub_cc),
                "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan,
                "vif_var1": vifs[f1], "pct_density_single_run_eq1": 100.0 * n_sat / n_def,
                "pct_density_eq1": 100.0 * n_d1 / n_def,
            })
    pd.DataFrame(col_rows).to_csv(RES / "collinearity_and_density_saturation.csv", index=False)

    # Print key diagnostics
    print("\n=== PRIOR BOUNDARY VALIDITY (4-COHORT POOLED, n=734) ===")
    bnd_df = pd.DataFrame(bnd_rows)
    print(bnd_df[bnd_df["subset"] == "4Cohort_Pooled"].to_string(index=False))
    print("\n=== DENSITY SATURATION & VIFs ===")
    col_df = pd.DataFrame(col_rows)
    print(col_df[(col_df["subset"] == "4Cohort_Pooled") & (col_df["analysis_type"] == "vif_summary")][["var1", "n_complete", "vif_var1", "pct_density_single_run_eq1", "pct_density_eq1"]].to_string(index=False))
    sh_c = enriched[enriched["cohort"] == "SHDB"]
    print(f"\nSHDB clinical completeness: n_eps={len(sh_c)}, raw_patients={sh_c['raw_patient'].nunique()}, records={sh_c['record'].nunique()}, non-null age/lad/lvef={sh_c['f8_lad_mm'].notna().sum()}")


if __name__ == "__main__":
    main()
