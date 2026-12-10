#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF V2.2 Task 2: Fixed-Grid 12h Prediction Error Decomposition.

Exports in experiments/density_af_transition_dynamics_v2_2_closeout/:
  - fixed_grid_patient_predictions.csv
  - fixed_grid_state_stratified_metrics.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
from density_fast import exact_density
butk_mod = import_module("02_exact_butkuviene_aggregation")

SEED = 2027
N_BOOT = 2000


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def build_fixed_grid_cohort(ri: pd.DataFrame, bs: pd.DataFrame) -> pd.DataFrame:
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    rec_rows = []
    for _, br in bs.sort_values(["cohort", "patient", "record"]).iterrows():
        coh, rec, pt = br["cohort"], br["record"], f"{br['cohort']}:{br['patient']}"
        g = ri_by_rec[(coh, rec)]
        rec_end = float(g["end_sec"].max())
        if rec_end < 43200.0 - 1e-6:
            continue
        unk = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        t0_found = None
        for _, iv in g[g["rhythm"] != "unknown"].iterrows():
            t0 = float(iv["start_sec"])
            if t0 + 43200.0 > rec_end + 1e-6:
                break
            if clip_sum(unk, t0, t0 + 43200.0) <= 1e-6:
                t0_found = t0
                break
        if t0_found is None:
            continue

        t_mid, t_end = t0_found + 21600.0, t0_found + 43200.0
        af_all = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        clips_pre = [(max(a, t0_found) - t0_found, min(b, t_mid) - t0_found) for a, b in af_all if b > t0_found and a < t_mid]
        clips_pre = [(a, b) for a, b in clips_pre if b > a]
        b_pre = sum(b - a for a, b in clips_pre) / 21600.0
        dens_pre = exact_density(clips_pre, 21600.0) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan
        agg_pre = butk_mod.butkuviene_time_aggregation(clips_pre, 21600.0, n_grid=201) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan

        clips_fut = [(max(a, t_mid) - t_mid, min(b, t_end) - t_mid) for a, b in af_all if b > t_mid and a < t_end]
        clips_fut = [(a, b) for a, b in clips_fut if b > a]
        af_fut_min = sum(b - a for a, b in clips_fut) / 60.0
        longest_fut_min = max((b - a for a, b in clips_fut), default=0.0) / 60.0

        rec_rows.append({
            "cohort": coh,
            "record": rec,
            "patient": pt,
            "t0_sec": t0_found,
            "t_mid_sec": t_mid,
            "t_end_sec": t_end,
            "pre_burden": b_pre,
            "pre_zero": float(b_pre <= 1e-12),
            "pre_cont": float(b_pre >= 1.0 - 1e-12),
            "pre_density": dens_pre,
            "pre_aggregation": agg_pre,
            "pre_log_runs": float(np.log1p(len(clips_pre))),
            "pre_longest_min": max((b - a for a, b in clips_pre), default=0.0) / 60.0,
            "pre_last_dur_min": (clips_pre[-1][1] - clips_pre[-1][0]) / 60.0 if clips_pre else 0.0,
            "fut_af_min": af_fut_min,
            "fut_longest_min": longest_fut_min,
        })

    fg_df = (
        pd.DataFrame(rec_rows)
        .sort_values(["patient", "record", "t0_sec"])
        .drop_duplicates(subset=["patient"], keep="first")
        .reset_index(drop=True)
    )
    return fg_df


def assign_burden_stratum(b: float) -> str:
    if b < 0.10:
        return "lt10"
    elif b < 0.50:
        return "10_to_50"
    elif b < 0.90:
        return "50_to_90"
    else:
        return "gt90"


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    bs = pd.read_parquet(FROZEN / "stage1/beat_summary.parquet")

    fg_df = build_fixed_grid_cohort(ri, bs)
    fg_df["pre_density_fill"] = np.where(fg_df["pre_zero"] == 1, 0.0, np.where(fg_df["pre_cont"] == 1, 1.0, fg_df["pre_density"]))
    fg_df["pre_agg_fill"] = np.where(fg_df["pre_zero"] == 1, 0.0, np.where(fg_df["pre_cont"] == 1, 0.0, fg_df["pre_aggregation"]))
    fg_df["burden_stratum"] = fg_df["pre_burden"].apply(assign_burden_stratum)
    fg_df["state_group"] = np.where(
        fg_df["pre_zero"] == 1, "zero_AF", np.where(fg_df["pre_cont"] == 1, "continuous_AF", "defined_density")
    )

    cohs = sorted(fg_df["cohort"].unique())
    y = fg_df["fut_af_min"].to_numpy(float)
    pred_specs = {
        "1_Burden_CarryForward": None,
        "2_Burden_Plus_Indicators": ["pre_burden", "pre_zero", "pre_cont"],
        "3_Conv_History": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min"],
        "4_Conv_Plus_Charitos": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "pre_density_fill"],
        "5_Conv_Plus_Butkuviene": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "pre_agg_fill"],
    }

    preds = {k: np.zeros(len(fg_df)) for k in pred_specs}
    for c in cohs:
        tr, te = (fg_df["cohort"] != c).values, (fg_df["cohort"] == c).values
        preds["1_Burden_CarryForward"][te] = fg_df.loc[te, "pre_burden"].values * 360.0
        for mnm, cols in pred_specs.items():
            if cols is None:
                continue
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            Xtr = sc.fit_transform(imp.fit_transform(fg_df.loc[tr, cols]))
            Xte = sc.transform(imp.transform(fg_df.loc[te, cols]))
            reg = Ridge(alpha=10.0).fit(Xtr, y[tr])
            preds[mnm][te] = np.clip(reg.predict(Xte), 0.0, 360.0)

    for mnm, p in preds.items():
        fg_df[f"pred_{mnm}"] = p

    fg_df.to_csv(OUT_DIR / "fixed_grid_patient_predictions.csv", index=False)

    strata_defs = [
        ("All_Patients_MacroCohort", np.ones(len(fg_df), dtype=bool), True),
        ("All_Patients_Pooled", np.ones(len(fg_df), dtype=bool), False),
        ("Cohort_IRIDIA", (fg_df["cohort"] == "IRIDIA").values, False),
        ("Cohort_SHDB", (fg_df["cohort"] == "SHDB").values, False),
        ("Cohort_LTAFDB", (fg_df["cohort"] == "LTAFDB").values, False),
        ("State_ZeroAF", (fg_df["pre_zero"] == 1).values, False),
        ("State_ContinuousAF", (fg_df["pre_cont"] == 1).values, False),
        ("State_DefinedDensity", fg_df["pre_density"].notna().values, False),
        ("Burden_lt10pct_inclZero", (fg_df["pre_burden"] < 0.10).values, False),
        ("Burden_0_to_10pct_nonzero", ((fg_df["pre_burden"] > 1e-12) & (fg_df["pre_burden"] < 0.10)).values, False),
        ("Burden_10_to_50pct", ((fg_df["pre_burden"] >= 0.10) & (fg_df["pre_burden"] < 0.50)).values, False),
        ("Burden_50_to_90pct", ((fg_df["pre_burden"] >= 0.50) & (fg_df["pre_burden"] < 0.90)).values, False),
        ("Burden_gt90pct_inclCont", (fg_df["pre_burden"] >= 0.90).values, False),
        ("Burden_90_to_100pct_nonCont", ((fg_df["pre_burden"] >= 0.90) & (fg_df["pre_burden"] < 1.0 - 1e-12)).values, False),
    ]

    rng = np.random.default_rng(SEED)
    metrics_rows = []
    base_all_err = np.abs(y - preds["3_Conv_History"])

    for s_name, mask, is_macro in strata_defs:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        y_s = y[idx]
        c_s = fg_df.loc[idx, "cohort"].values
        base_err_s = base_all_err[idx]

        for mnm, p_all in preds.items():
            p_s = p_all[idx]
            err_s = np.abs(y_s - p_s)
            signed_s = p_s - y_s

            if is_macro:
                sub_cohs = sorted(np.unique(c_s))
                mae_val = float(np.mean([np.mean(err_s[c_s == c]) for c in sub_cohs]))
                rmse_val = float(np.mean([np.sqrt(mean_squared_error(y_s[c_s == c], p_s[c_s == c])) for c in sub_cohs]))
                signed_val = float(np.mean([np.mean(signed_s[c_s == c]) for c in sub_cohs]))
                base_mae_val = float(np.mean([np.mean(base_err_s[c_s == c]) for c in sub_cohs]))
                pts_by_c = {c: np.where(c_s == c)[0] for c in sub_cohs}
                boot_d = []
                for _ in range(N_BOOT):
                    cm = [np.mean((err_s - base_err_s)[rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True)]) for c in sub_cohs]
                    boot_d.append(np.mean(cm))
            else:
                mae_val = float(mean_absolute_error(y_s, p_s))
                rmse_val = float(np.sqrt(mean_squared_error(y_s, p_s)))
                signed_val = float(np.mean(signed_s))
                base_mae_val = float(mean_absolute_error(y_s, preds["3_Conv_History"][idx]))
                boot_d = []
                diff_vec = err_s - base_err_s
                n_s = len(idx)
                for _ in range(N_BOOT):
                    bi = rng.integers(0, n_s, size=n_s)
                    boot_d.append(float(np.mean(diff_vec[bi])))

            metrics_rows.append({
                "stratum": s_name,
                "n_patients": int(len(idx)),
                "mean_obs_fut_af_min": float(np.mean(y_s)),
                "model": mnm,
                "mae_min": mae_val,
                "rmse_min": rmse_val,
                "mean_signed_error_min": signed_val,
                "delta_mae_vs_conv_history": mae_val - base_mae_val,
                "ci95_delta_mae_lo": float(np.percentile(boot_d, 2.5)),
                "ci95_delta_mae_hi": float(np.percentile(boot_d, 97.5)),
            })

    m_df = pd.DataFrame(metrics_rows)
    m_df.to_csv(OUT_DIR / "fixed_grid_state_stratified_metrics.csv", index=False)

    print(f"Fixed-grid cohort: N={len(fg_df)} patients (zero={int((fg_df['pre_zero']==1).sum())}, cont={int((fg_df['pre_cont']==1).sum())}, defined_dens={int(fg_df['pre_density'].notna().sum())})")
    key_strata = ["All_Patients_MacroCohort", "State_ZeroAF", "State_ContinuousAF", "State_DefinedDensity"]
    print(m_df[m_df["stratum"].isin(key_strata)][["stratum", "n_patients", "model", "mae_min", "rmse_min", "mean_signed_error_min", "delta_mae_vs_conv_history", "ci95_delta_mae_lo", "ci95_delta_mae_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
