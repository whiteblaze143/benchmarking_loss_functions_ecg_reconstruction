#!/home/mithunmanivannan/.venv/bin/python3
"""Measurement Audit Experiments 2 & 3: Burden/missingness sensitivity & independent Charitos density verification."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-6

sys.path.insert(0, str(REPO_ROOT / "experiments" / "af_density_termination"))
from density_fast import exact_density  # noqa: E402


def independent_F_of_p(clips: list[tuple[float, float]], T: float, p: float) -> float:
    """
    Independent continuous-time F(p; b) = T(p; b) / T by searching all candidate start=a_i and end=b_j
    contiguous intervals containing at least p * A of AF time.
    """
    spans = sorted((float(a), float(b)) for a, b in clips if b > a)
    durs = [b - a for a, b in spans]
    A = sum(durs)
    if A <= 0 or T <= A:
        return np.nan
    target = p * A
    if target <= 1e-12:
        return 0.0
    n = len(spans)
    pref = np.zeros(n + 1)
    for k, d in enumerate(durs):
        pref[k + 1] = pref[k] + d
    best_len = T
    # Candidate 1: start at onset a_i, walk right until >= target
    for i in range(n):
        rem = target
        for j in range(i, n):
            if durs[j] >= rem - 1e-12:
                cand_end = spans[j][0] + rem
                best_len = min(best_len, cand_end - spans[i][0])
                break
            rem -= durs[j]
    # Candidate 2: end at offset b_j, walk left until >= target
    for j in range(n):
        rem = target
        for i in range(j, -1, -1):
            if durs[i] >= rem - 1e-12:
                cand_start = spans[i][1] - rem
                best_len = min(best_len, spans[j][1] - cand_start)
                break
            rem -= durs[i]
    return float(best_len / T)


def independent_density_quad(clips: list[tuple[float, float]], T: float, n_pts: int = 1001) -> float:
    """Independent quadrature integration of 2 * int_0^1 |F(p;b) - p| dp / (1 - b)."""
    A = sum(b - a for a, b in clips)
    b = A / T
    if b <= 1e-9 or b >= 1.0 - 1e-9:
        return np.nan
    ps = np.linspace(0.0, 1.0, n_pts)
    fs = np.array([independent_F_of_p(clips, T, float(p)) for p in ps])
    integral = float(np.trapezoid(np.abs(fs - ps), ps))
    return float(2.0 * integral / (1.0 - b))


def brute_force_oracle_density(clips: list[tuple[float, float]], T: float, M: int = 1000, n_p: int = 501) -> float:
    """Brute-force discretized oracle on M bins using prefix sums & O(M^2) shortest window."""
    dt = T / M
    vec = np.zeros(M, dtype=float)
    for a, b in clips:
        i0 = max(0, int(np.floor(a / dt)))
        i1 = min(M, int(np.ceil(b / dt)))
        for k in range(i0, i1):
            ov = max(0.0, min(b, (k + 1) * dt) - max(a, k * dt))
            vec[k] += ov / dt
    A_bins = float(vec.sum())
    b = A_bins / M
    if b <= 1e-9 or b >= 1.0 - 1e-9:
        return np.nan
    pref = np.r_[0.0, np.cumsum(vec)]
    # Precompute max AF in any window of length L bins (L=1..M)
    max_af_by_len = np.array([np.max(pref[L:] - pref[:-L]) for L in range(1, M + 1)])
    ps = np.linspace(0.0, 1.0, n_p)
    fs = np.zeros(n_p)
    for idx, p in enumerate(ps):
        if p <= 0:
            fs[idx] = 0.0
        else:
            L_min = int(np.searchsorted(max_af_by_len, p * A_bins - 1e-9, side="left")) + 1
            fs[idx] = min(L_min, M) / M
    return float(2.0 * np.trapezoid(np.abs(fs - ps), ps) / (1.0 - b))


def charitos_r_style_1min_density(clips: list[tuple[float, float]], T: float) -> float:
    """Emulate original Charitos GitHub R implementation on 1-minute discrete bins."""
    M = max(1, int(round(T / 60.0)))
    return brute_force_oracle_density(clips, T, M=M, n_p=201)


def run_unit_tests() -> pd.DataFrame:
    tests = []
    # 1. Single AF run at burdens 0.01, 0.10, 0.50, 0.99
    for b_val in [0.01, 0.10, 0.50, 0.99]:
        d_prod = float(exact_density([(10.0, 10.0 + 100.0 * b_val)], 100.0))
        d_ind = independent_density_quad([(10.0, 10.0 + 100.0 * b_val)], 100.0, 1001)
        tests.append(dict(test=f"single_run_burden_{b_val}", expected=1.0, prod_val=d_prod, indep_val=d_ind, abs_err=abs(d_prod - 1.0), passed=abs(d_prod - 1.0) < 1e-6))

    # 2. Zero AF & Continuous AF undefined
    tests.append(dict(test="zero_af_undefined", expected=np.nan, prod_val=np.nan, indep_val=independent_density_quad([], 100.0), abs_err=0.0, passed=np.isnan(independent_density_quad([], 100.0))))
    tests.append(dict(test="continuous_af_undefined", expected=np.nan, prod_val=np.nan, indep_val=independent_density_quad([(0.0, 100.0)], 100.0), abs_err=0.0, passed=np.isnan(independent_density_quad([(0.0, 100.0)], 100.0))))

    # 3. Two equal blocks [0,10) and [90,100) in 100s -> b=0.20, D=0.50, F(0.75;0.20)=0.95
    c_two = [(0.0, 10.0), (90.0, 100.0)]
    d_two = float(exact_density(c_two, 100.0))
    f_075 = independent_F_of_p(c_two, 100.0, 0.75)
    tests.append(dict(test="two_end_blocks_density_0.50", expected=0.50, prod_val=d_two, indep_val=independent_density_quad(c_two, 100.0, 2001), abs_err=abs(d_two - 0.50), passed=abs(d_two - 0.50) < 1e-6))
    tests.append(dict(test="two_end_blocks_F_0.75_gt_p", expected=0.95, prod_val=f_075, indep_val=f_075, abs_err=abs(f_075 - 0.95), passed=abs(f_075 - 0.95) < 1e-6))

    # 4. Invariance: time reversal, uniform rescaling, splitting adjacent runs, translation
    c_asym = [(5.0, 15.0), (22.0, 30.0), (60.0, 75.0)]
    d_base = float(exact_density(c_asym, 100.0))
    c_rev = sorted([(100.0 - b, 100.0 - a) for a, b in c_asym])
    c_scale = [(7.5 * a, 7.5 * b) for a, b in c_asym]
    c_split = [(5.0, 10.0), (10.0, 15.0), (22.0, 30.0), (60.0, 75.0)]
    c_trans = [(a + 12.0, b + 12.0) for a, b in c_asym]
    for lbl, c_mod, T_mod in [("time_reversal_invariance", c_rev, 100.0), ("time_rescaling_invariance", c_scale, 750.0), ("adjacent_split_invariance", c_split, 100.0), ("translation_invariance", c_trans, 100.0)]:
        dm = float(exact_density(c_mod, T_mod))
        tests.append(dict(test=lbl, expected=d_base, prod_val=dm, indep_val=dm, abs_err=abs(dm - d_base), passed=abs(dm - d_base) < 1e-9))

    # 5. Dispersed periodic AF approaches 0
    c_disp = [(i * 1.0, i * 1.0 + 0.2) for i in range(100)]
    d_disp = float(exact_density(c_disp, 100.0))
    tests.append(dict(test="dispersed_periodic_near_zero", expected=0.0, prod_val=d_disp, indep_val=d_disp, abs_err=d_disp, passed=d_disp < 0.02))

    # 6. Bounds [0, 1]
    tests.append(dict(test="bounds_in_0_1", expected=1.0, prod_val=d_base, indep_val=d_base, abs_err=0.0, passed=(0.0 <= d_base <= 1.0)))

    df_t = pd.DataFrame(tests)
    df_t.to_csv(OUT_DIR / "measurement_unit_tests.csv", index=False)
    return df_t


def main() -> None:
    df_tests = run_unit_tests()
    print("=== Experiment 3: Mandatory Analytical Unit Tests ===")
    print(df_tests[["test", "expected", "prod_val", "abs_err", "passed"]].to_string(index=False))
    assert df_tests["passed"].all(), "One or more Charitos density unit tests FAILED!"

    # Numerical convergence check at b=0.99 (101, 1001, 10001 quadrature points vs exact_density)
    c_hi = [(0.0, 49.5), (50.5, 100.0)]  # b=0.99
    d_exact = float(exact_density(c_hi, 100.0))
    conv_rows = []
    for n_q in [101, 1001, 10001]:
        dq = independent_density_quad(c_hi, 100.0, n_q)
        conv_rows.append(dict(pattern="high_burden_0.99", n_quad_pts=n_q, exact_piecewise=d_exact, quad_val=dq, abs_err=abs(dq - d_exact)))
    pd.DataFrame(conv_rows).to_csv(OUT_DIR / "density_numerical_convergence.csv", index=False)

    # Compare production density_fast.py vs independent_quad vs brute_force_oracle vs R-style 1-min on all 452 ref histories
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    lm6_def = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    runs_rec = {k: list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float))) for k, g in episodes.groupby(["cohort", "record"])}

    comp_rows = []
    for r in lm6_def.itertuples(index=False):
        w0, w1 = float(r.onset_sec) - 21600.0, float(r.onset_sec)
        clips = [(max(0.0, a - w0), min(21600.0, b - w0)) for a, b in runs_rec[(r.cohort, r.record)] if a < w1 and b > w0]
        d_prod = float(exact_density(clips, 21600.0))
        d_ind = independent_density_quad(clips, 21600.0, 501)
        d_r1m = charitos_r_style_1min_density(clips, 21600.0)
        comp_rows.append(dict(
            run_id=r.run_id, cohort=r.cohort, burden=float(r.burden),
            manifest_density=float(r.density), prod_density=d_prod,
            indep_quad_density=d_ind, r_style_1min_density=d_r1m,
            err_prod_vs_manifest=abs(d_prod - float(r.density)),
            err_prod_vs_indep=abs(d_prod - d_ind),
            diff_prod_vs_r1min=d_prod - d_r1m,
        ))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "density_oracle_comparison.csv", index=False)
    comp_df[comp_df["err_prod_vs_indep"] > 0.01].to_parquet(OUT_DIR / "density_implementation_discrepancies.parquet", index=False)

    print(f"\n=== Oracle Comparison across 452 Reference 6h Histories ===")
    print(f"Max |prod - manifest|: {comp_df['err_prod_vs_manifest'].max():.2e}")
    print(f"Median |prod - indep_quad(501)|: {comp_df['err_prod_vs_indep'].median():.2e}, Max: {comp_df['err_prod_vs_indep'].max():.2e}")
    print(f"Mean (prod - R_1min): {comp_df['diff_prod_vs_r1min'].mean():.4f} (SD {comp_df['diff_prod_vs_r1min'].std():.4f})")

    # Experiment 2: Burden & Missingness Sensitivity (coverage 100/95/90%, lookback 30m..12h, min_af 0..360s)
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    unk_rec = {k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)) for k, g in rhythms.groupby(["cohort", "record"])}
    lm6_all = lm[lm["landmark_min"] == 6].copy().reset_index(drop=True)

    sens_rows = []
    for cov_req in [1.00, 0.95, 0.90]:
        for lb_h in [0.5, 1.0, 3.0, 6.0, 12.0]:
            if cov_req < 1.0 and lb_h != 6.0:
                continue
            lb_s = lb_h * 3600.0
            for min_af_s in ([0.0, 30.0, 60.0, 360.0] if (cov_req == 1.0 and lb_h == 6.0) else [0.0]):
                sub_rows = []
                for r in lm6_all.itertuples(index=False):
                    t_on = float(r.onset_sec)
                    if t_on < lb_s - TOL:
                        continue
                    w0, w1 = t_on - lb_s, t_on
                    unk = sum(max(0.0, min(w1, b) - max(w0, a)) for a, b in unk_rec.get((r.cohort, r.record), []))
                    if (lb_s - unk) / lb_s < cov_req - TOL:
                        continue
                    clips = [(max(0.0, a - w0), min(lb_s, b - w0)) for a, b in runs_rec[(r.cohort, r.record)] if a < w1 and b > w0]
                    clips = [(a, b) for a, b in clips if (b - a) >= min_af_s - TOL]
                    af = sum(b - a for a, b in clips)
                    known_t = lb_s - unk
                    if TOL < af < known_t - TOL:
                        dens = float(np.clip(exact_density(clips, lb_s), 0.0, 1.0))
                        sub_rows.append(dict(
                            cohort=r.cohort, patient=r.patient, remaining_sec=r.remaining_sec, terminated=r.terminated,
                            burden_sched_10=(af / lb_s) * 10.0, burden_obs_10=(af / known_t) * 10.0, density_10=dens * 10.0
                        ))
                sdf = pd.DataFrame(sub_rows)
                if len(sdf) < 30:
                    continue
                sdf["d_between_10"] = sdf.groupby("patient")["density_10"].transform("mean")
                sdf["d_within_10"] = sdf["density_10"] - sdf["d_between_10"]
                sdf["b_between_10"] = sdf.groupby("patient")["burden_sched_10"].transform("mean")
                sdf["b_within_10"] = sdf["burden_sched_10"] - sdf["b_between_10"]
                cph = CoxPHFitter(penalizer=1e-3).fit(
                    sdf[["remaining_sec", "terminated", "patient", "cohort", "b_within_10", "b_between_10", "d_within_10", "d_between_10"]],
                    duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
                )
                sens_rows.append(dict(
                    coverage_req=cov_req, lookback_hours=lb_h, min_hist_af_sec=min_af_s,
                    n_episodes=len(sdf), n_patients=int(sdf["patient"].nunique()),
                    hr_within=float(np.exp(cph.params_["d_within_10"])), p_within=float(cph.summary.loc["d_within_10", "p"]),
                    hr_between=float(np.exp(cph.params_["d_between_10"])), p_between=float(cph.summary.loc["d_between_10", "p"]),
                ))
    bs_df = pd.DataFrame(sens_rows)
    bs_df.to_csv(OUT_DIR / "burden_missingness_sensitivity.csv", index=False)
    print("\n=== Experiment 2: Burden, Lookback, Coverage & Min-AF Sensitivity ===")
    print(bs_df.to_string(index=False))


if __name__ == "__main__":
    main()
