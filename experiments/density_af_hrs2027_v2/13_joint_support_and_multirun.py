#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 13: Joint density-burden empirical-support surface, paired diff CIs, and multirun sensitivity."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from patsy import dmatrix
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
T_BINS = [360.0, 900.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 86400.0]


def expand_elapsed(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, r in enumerate(df.itertuples(index=False)):
        dur = float(r.dur_sec)
        term = bool(r.terminated)
        for b_idx, (t0, t1) in enumerate(zip(T_BINS[:-1], T_BINS[1:])):
            if dur <= t0:
                break
            dt = min(dur, t1) - t0
            if dt <= 1e-6:
                continue
            ev = int(term and (dur <= t1 + 1e-6))
            w_bin = 1.0 if (ev == 1 or dur >= t1 - 1e-6) else max(dt / (t1 - t0), 1e-3)
            t_mid = 0.5 * (t0 + t1)
            rows.append(
                dict(
                    ep_idx=idx, patient=r.patient, cohort=r.cohort,
                    log_t=float(np.log(t_mid / 360.0)), event=ev, w_bin=w_bin,
                    burden=float(r.burden), density=float(r.density),
                )
            )
    return pd.DataFrame(rows)


def make_X(edf: pd.DataFrame) -> np.ndarray:
    coh_d = np.column_stack([
        (edf["cohort"].to_numpy() == "LTAFDB").astype(float),
        (edf["cohort"].to_numpy() == "SHDB").astype(float),
    ])
    lt = edf["log_t"].to_numpy(float)
    b = edf["burden"].to_numpy(float)
    d = edf["density"].to_numpy(float)
    return np.column_stack([lt, lt ** 2, coh_d, b, b ** 2, d, d ** 2, d * lt])


def pred_1h_at(clf: LogisticRegression, t_min: float, b_val: float, d_val: float, coh_props: dict) -> float:
    t_sec = t_min * 60.0
    p_coh = 0.0
    for coh_name, w_c in coh_props.items():
        surv = 1.0
        for step_k in range(4):
            tk_mid = t_sec + (step_k + 0.5) * 900.0
            b_idx = min(int(np.searchsorted(T_BINS[1:], tk_mid, side="right")), len(T_BINS) - 2)
            bin_w = T_BINS[b_idx + 1] - T_BINS[b_idx]
            tmp = pd.DataFrame({"log_t": [float(np.log(tk_mid / 360.0))], "cohort": [coh_name], "burden": [b_val], "density": [d_val]})
            hb = float(clf.predict_proba(make_X(tmp))[:, 1][0])
            rate = -np.log(max(1.0 - hb, 1e-6)) / bin_w
            surv *= float(np.exp(-rate * 900.0))
        p_coh += w_c * (1.0 - surv)
    return float(p_coh)


def main() -> None:
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    df = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    edf = expand_elapsed(df)
    coh_props = df["cohort"].value_counts(normalize=True).to_dict()

    clf = LogisticRegression(C=5.0, max_iter=1000).fit(make_X(edf), edf["event"].to_numpy(int), sample_weight=edf["w_bin"].to_numpy(float))

    # Principled joint-support rule:
    # |burden - b_target| <= 0.10 and |density - d_target| <= 0.12 at dur_sec >= t_min*60
    # Require >=10 episodes, >=5 unique patients, >=2 cohorts
    burden_targets = [("Low_0.15", 0.15), ("Moderate_0.35", 0.35), ("High_0.65", 0.65)]
    t_mins = [6, 30, 60, 120]
    d_targets = [0.20, 0.50, 0.80, 0.90]

    cells = []
    for b_lbl, b_t in burden_targets:
        for t_m in t_mins:
            at_risk = df[df["dur_sec"] >= t_m * 60.0]
            for d_t in d_targets:
                near = at_risk[((at_risk["burden"] - b_t).abs() <= 0.10) & ((at_risk["density"] - d_t).abs() <= 0.12)]
                n_ep = len(near)
                n_pt = int(near["patient"].nunique())
                n_coh = int(near["cohort"].nunique())
                sup = bool(n_ep >= 10 and n_pt >= 5 and n_coh >= 2)
                p_est = pred_1h_at(clf, t_m, b_t, d_t, coh_props) if sup else np.nan
                cells.append(dict(
                    burden_stratum=b_lbl, burden_target=b_t, elapsed_min=t_m, density_target=d_t,
                    joint_n_episodes=n_ep, joint_n_patients=n_pt, joint_n_cohorts=n_coh,
                    empirically_supported=sup, cond_1h_term_prob=p_est,
                ))

    # Paired patient-bootstrap for individual supported cells AND absolute differences vs D=0.50 / D=0.20
    sup_idx = [i for i, c in enumerate(cells) if c["empirically_supported"]]
    rng = np.random.default_rng(SEED)
    patients = df["patient"].unique()
    ep_by_pt = {p: np.where(df["patient"].to_numpy() == p)[0] for p in patients}
    edf_by_ep = {ep: edf[edf["ep_idx"] == ep] for ep in range(len(df))}

    boot_mat = np.full((N_BOOT, len(cells)), np.nan, dtype=float)
    for b in range(N_BOOT):
        s_pts = rng.choice(patients, size=len(patients), replace=True)
        s_eps = np.concatenate([ep_by_pt[p] for p in s_pts])
        bdf = pd.concat([edf_by_ep[ep] for ep in s_eps], ignore_index=True)
        try:
            cb = LogisticRegression(C=5.0, max_iter=500).fit(make_X(bdf), bdf["event"].to_numpy(int), sample_weight=bdf["w_bin"].to_numpy(float))
            for idx_c in sup_idx:
                c = cells[idx_c]
                boot_mat[b, idx_c] = pred_1h_at(cb, c["elapsed_min"], c["burden_target"], c["density_target"], coh_props)
        except Exception:
            continue

    # Build lookup for baseline density (D=0.50 or lowest supported D in same (burden_stratum, elapsed_min))
    for i, c in enumerate(cells):
        if not c["empirically_supported"]:
            c["prob_ci_low"] = c["prob_ci_high"] = c["abs_diff_vs_ref"] = c["diff_ci_low"] = c["diff_ci_high"] = np.nan
            c["ref_density"] = np.nan
            continue
        vals = boot_mat[:, i]
        vals = vals[np.isfinite(vals)]
        c["prob_ci_low"], c["prob_ci_high"] = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        # Find reference cell in same (burden_stratum, elapsed_min) with smallest supported density
        peers = [(j, cells[j]["density_target"]) for j in sup_idx if cells[j]["burden_stratum"] == c["burden_stratum"] and cells[j]["elapsed_min"] == c["elapsed_min"]]
        ref_j, ref_d = min(peers, key=lambda x: x[1])
        c["ref_density"] = ref_d
        if ref_j == i:
            c["abs_diff_vs_ref"] = 0.0
            c["diff_ci_low"] = c["diff_ci_high"] = 0.0
        else:
            d_vals = boot_mat[:, i] - boot_mat[:, ref_j]
            d_vals = d_vals[np.isfinite(d_vals)]
            c["abs_diff_vs_ref"] = float(c["cond_1h_term_prob"] - cells[ref_j]["cond_1h_term_prob"])
            c["diff_ci_low"], c["diff_ci_high"] = float(np.percentile(d_vals, 2.5)), float(np.percentile(d_vals, 97.5))

    surf_df = pd.DataFrame(cells)
    surf_df.to_csv(V2_DIR / "joint_density_burden_support.csv", index=False)

    # 2. Single-run saturation vs Multirun sensitivity (runs == 1 vs runs >= 2)
    df["burden_10"] = df["burden"] * 10.0
    df["density_10"] = df["density"] * 10.0
    df["is_single_run"] = (df["runs"] == 1)

    mr_rows = []
    for lbl, sub in [
        ("ALL_defined_6h", df),
        ("Multirun_only_ge2_runs", df[df["runs"] >= 2].copy()),
        ("SingleRun_only_1_run", df[df["runs"] == 1].copy()),
    ]:
        if len(sub) < 20 or sub["terminated"].sum() < 10:
            continue
        cph = CoxPHFitter(penalizer=1e-3).fit(
            sub[["remaining_sec", "terminated", "patient", "cohort", "burden_10", "density_10"]],
            duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
        )
        ci = cph.confidence_intervals_.loc["density_10"]
        mr_rows.append(dict(
            subset=lbl, model="M3_Burden_Density",
            n_episodes=len(sub), n_patients=int(sub["patient"].nunique()), n_events=int(sub["terminated"].sum()),
            median_density=float(sub["density"].median()), frac_density_ge099=float((sub["density"] >= 0.99).mean()),
            hr_per_010=float(np.exp(cph.params_["density_10"])),
            ci_low=float(np.exp(ci.iloc[0])), ci_high=float(np.exp(ci.iloc[1])),
            p_value=float(cph.summary.loc["density_10", "p"]),
        ))
        # Also Mundlak within/between on Multirun_only
        if lbl == "Multirun_only_ge2_runs":
            sub["d_between_10"] = sub.groupby("patient")["density_10"].transform("mean")
            sub["d_within_10"] = sub["density_10"] - sub["d_between_10"]
            sub["b_between_10"] = sub.groupby("patient")["burden_10"].transform("mean")
            sub["b_within_10"] = sub["burden_10"] - sub["b_between_10"]
            cph_m = CoxPHFitter(penalizer=1e-3).fit(
                sub[["remaining_sec", "terminated", "patient", "cohort", "b_within_10", "b_between_10", "d_within_10", "d_between_10"]],
                duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
            )
            for term in ["d_within_10", "d_between_10"]:
                ci_m = cph_m.confidence_intervals_.loc[term]
                mr_rows.append(dict(
                    subset=lbl, model=f"Mundlak_{term}",
                    n_episodes=len(sub), n_patients=int(sub["patient"].nunique()), n_events=int(sub["terminated"].sum()),
                    median_density=float(sub["density"].median()), frac_density_ge099=float((sub["density"] >= 0.99).mean()),
                    hr_per_010=float(np.exp(cph_m.params_[term])),
                    ci_low=float(np.exp(ci_m.iloc[0])), ci_high=float(np.exp(ci_m.iloc[1])),
                    p_value=float(cph_m.summary.loc[term, "p"]),
                ))

    mr_df = pd.DataFrame(mr_rows)
    mr_df.to_csv(V2_DIR / "multirun_density_sensitivity.csv", index=False)

    print("=== Experiment 13: Joint Support & Multirun Sensitivity ===")
    print("\nEmpirically Supported Surface Cells (n_ep>=10, n_pt>=5, n_coh>=2):")
    sup_df = surf_df[surf_df["empirically_supported"]]
    print(sup_df[["burden_stratum", "elapsed_min", "density_target", "joint_n_episodes", "joint_n_patients", "cond_1h_term_prob", "prob_ci_low", "prob_ci_high", "abs_diff_vs_ref", "diff_ci_low", "diff_ci_high"]].to_string(index=False))
    print("\nMultirun vs Single-Run Sensitivity:")
    print(mr_df.to_string(index=False))


if __name__ == "__main__":
    main()
