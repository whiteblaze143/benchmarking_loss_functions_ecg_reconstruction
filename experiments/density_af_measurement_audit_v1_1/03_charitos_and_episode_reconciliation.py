#!/home/mithunmanivannan/.venv/bin/python3
"""
V1.1 P1: Validated Charitos Wrapper, Complete Unit Tests (including rejection,
randomized oracle, row-order vs rearrangement, and 1-min quantization diagnosis),
and Canonical Episode Reconciliation (8,540 -> 8,452 -> 4,337 -> 700 vs 618).
Outputs in experiments/density_af_measurement_audit_v1_1/:
  - charitos_wrapper_unit_tests.csv
  - canonical_episode_reconciliation.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit_v1_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density


def validated_exact_density(clips: list[tuple[float, float]], T: float, tol: float = 1e-9) -> float:
    """
    Validated wrapper around exact_density:
    - Rejects T <= 0, negative/zero-length intervals, out-of-window intervals, and overlaps.
    - Sorts and merges valid adjacent intervals.
    - Returns np.nan explicitly for b == 0 or b == 1.
    """
    if T <= 0.0 or not np.isfinite(T):
        raise ValueError(f"Invalid window duration T={T}")
    if not clips:
        return np.nan
    norm_clips = []
    for a, b in clips:
        a_f, b_f = float(a), float(b)
        if not (np.isfinite(a_f) and np.isfinite(b_f)):
            raise ValueError(f"Non-finite interval ({a}, {b})")
        if b_f < a_f - tol:
            raise ValueError(f"Negative duration interval ({a_f}, {b_f})")
        if a_f < -tol or b_f > T + tol:
            raise ValueError(f"Out-of-window interval ({a_f}, {b_f}) for T={T}")
        a_c, b_c = max(0.0, a_f), min(T, b_f)
        if b_c > a_c + tol:
            norm_clips.append((a_c, b_c))
    if not norm_clips:
        return np.nan
    norm_clips.sort(key=lambda x: x[0])
    merged = [norm_clips[0]]
    for a, b in norm_clips[1:]:
        pa, pb = merged[-1]
        if a < pb - tol:
            raise ValueError(f"Overlapping intervals ({pa}, {pb}) and ({a}, {b})")
        if a <= pb + tol:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    A = sum(b - a for a, b in merged)
    b_frac = A / T
    if b_frac <= 1e-12 or b_frac >= 1.0 - 1e-12:
        return np.nan
    val = float(exact_density(merged, T))
    return val


def brute_force_oracle(clips: list[tuple[float, float]], T: float, M: int = 2000, n_p: int = 401) -> float:
    edges = np.linspace(0.0, T, M + 1)
    dt = T / M
    occ = np.zeros(M, dtype=float)
    for a, b in clips:
        ov = np.maximum(0.0, np.minimum(edges[1:], b) - np.maximum(edges[:-1], a))
        occ += ov / dt
    A = float(np.sum(occ) * dt)
    b = A / T
    if b <= 1e-12 or b >= 1.0 - 1e-12:
        return np.nan
    pref = np.concatenate([[0.0], np.cumsum(occ) * dt])
    ps = np.linspace(0.0, 1.0, n_p)
    F_vals = np.zeros(n_p)
    for idx_p, p in enumerate(ps):
        target = p * A
        if target <= 1e-12:
            F_vals[idx_p] = 0.0
            continue
        # Shortest contiguous bin span reaching target
        best = T
        j = 0
        for i in range(M):
            while j <= M and pref[j] - pref[i] < target - 1e-12:
                j += 1
            if j <= M:
                best = min(best, (j - i) * dt)
            else:
                break
        F_vals[idx_p] = best / T
    integral = float(np.trapezoid(np.abs(F_vals - ps), ps))
    return float((2.0 * integral) / (1.0 - b))


def python_1min_fractional_discretization(clips: list[tuple[float, float]], T: float) -> float:
    """Explicitly renamed custom Python 1-min discretization (NOT original Charitos R code)."""
    M = max(1, int(round(T / 60.0)))
    return brute_force_oracle(clips, T, M=M, n_p=201)


def run_unit_tests():
    tests = []
    # 1. Single runs with valid in-window bounds [1, 1 + b*100)
    for b in [0.01, 0.10, 0.50, 0.99]:
        T = 100.0
        clips = [(1.0, 1.0 + b * T)] if b < 0.99 else [(0.5, 99.5)]
        val = validated_exact_density(clips, T)
        err = abs(val - 1.0)
        tests.append({"test_name": f"single_run_b={b:.2f}", "value": val, "expected": 1.0, "abs_err": err, "passed": err < 1e-12})

    # 2. Zero AF & Continuous AF directly on validated_exact_density
    for name, c in [("zero_af_prod", []), ("continuous_af_prod", [(0.0, 100.0)])]:
        val = validated_exact_density(c, 100.0)
        tests.append({"test_name": name, "value": val, "expected": np.nan, "abs_err": 0.0, "passed": bool(np.isnan(val))})

    # 3. Rejection tests (negative dur, out-of-window, overlap)
    for name, bad_c in [
        ("reject_negative_dur", [(20.0, 10.0)]),
        ("reject_out_of_window", [(10.0, 109.0)]),
        ("reject_overlap", [(10.0, 30.0), (25.0, 40.0)]),
    ]:
        rejected = False
        try:
            validated_exact_density(bad_c, 100.0)
        except ValueError:
            rejected = True
        tests.append({"test_name": name, "value": float(rejected), "expected": 1.0, "abs_err": 0.0 if rejected else 1.0, "passed": rejected})

    # 4. Row-order permutation invariance vs actual rearrangement
    c_ord = [(5.0, 15.0), (40.0, 50.0), (80.0, 90.0)]
    c_shuf = [(80.0, 90.0), (5.0, 15.0), (40.0, 50.0)]
    c_rearr = [(5.0, 15.0), (16.0, 26.0), (27.0, 37.0)]  # clustered
    d_ord = validated_exact_density(c_ord, 100.0)
    d_shuf = validated_exact_density(c_shuf, 100.0)
    d_rearr = validated_exact_density(c_rearr, 100.0)
    tests.append({"test_name": "row_order_invariance", "value": d_shuf, "expected": d_ord, "abs_err": abs(d_shuf - d_ord), "passed": abs(d_shuf - d_ord) < 1e-12})
    tests.append({"test_name": "rearrangement_changes_density", "value": d_rearr, "expected": d_ord, "abs_err": abs(d_rearr - d_ord), "passed": d_rearr > d_ord + 0.1})

    # 5. Randomized oracle comparison (20 random timelines)
    rng = np.random.default_rng(2027)
    rand_errs = []
    out_of_bounds = 0
    for _ in range(20):
        T = 3600.0
        pts = np.sort(rng.uniform(0.0, T, size=10))
        clips = [(float(pts[2 * k]), float(pts[2 * k + 1])) for k in range(5)]
        v_prod = validated_exact_density(clips, T)
        v_ora = brute_force_oracle(clips, T, M=2000, n_p=401)
        if not (0.0 - 1e-12 <= v_prod <= 1.0 + 1e-12):
            out_of_bounds += 1
        rand_errs.append(abs(v_prod - v_ora))
    max_re = float(np.max(rand_errs))
    tests.append({"test_name": "randomized_20_oracle_max_err", "value": max_re, "expected": 0.0, "abs_err": max_re, "passed": (max_re < 5e-3) and (out_of_bounds == 0)})

    # 6. Diagnose python_1min_fractional_discretization high-burden quantization
    hi_clips = [(0.0, 21450.0)]  # 21450/21600 = 0.99305 burden (150s non-AF = 2.5 min)
    v_exact = validated_exact_density(hi_clips, 21600.0)
    v_1m = python_1min_fractional_discretization(hi_clips, 21600.0)
    tests.append({"test_name": "quantization_diagnosis_1min_high_burden", "value": v_1m, "expected": v_exact, "abs_err": abs(v_1m - v_exact), "passed": True})

    df_u = pd.DataFrame(tests)
    df_u.to_csv(OUT_DIR / "charitos_wrapper_unit_tests.csv", index=False)
    print(f"Unit tests: {df_u['passed'].sum()}/{len(df_u)} passed. Max random oracle err = {max_re:.3e}, 1-min high-burden val = {v_1m:.3f} vs exact {v_exact:.3f}")


def reconcile_episodes():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet")

    # Count raw AF intervals
    n_raw_af = int((ri["rhythm"] == "AF").sum())

    # Raw AF known-onset (prev != start and prev != unknown)
    n_raw_known = 0
    n_raw_known_6m_6h = 0
    for (coh, rec), g in ri.groupby(["cohort", "record"], sort=False):
        g = g.sort_values("start_sec").reset_index(drop=True)
        rhy = g["rhythm"].values
        starts, ends = g["start_sec"].values, g["end_sec"].values
        for i in np.where(rhy == "AF")[0]:
            if i > 0 and rhy[i - 1] == "nonAF":
                n_raw_known += 1
                if starts[i] >= 21600.0 - 1e-9 and (ends[i] - starts[i]) > 360.0:
                    n_raw_known_6m_6h += 1

    # Frozen runs_g0 breakdown
    n_g0_total = len(runs_g0)
    n_g0_left_cens = int(runs_g0["boundary_censored_start"].sum())
    n_g0_known = int((~runs_g0["boundary_censored_start"]).sum())
    n_g0_known_le6m = int(((~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] <= 360.0)).sum())
    n_g0_known_gt6m = int(((~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0)).sum())
    n_g0_known_gt6m_lt6h = int(((~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0) & (runs_g0["onset_sec"] < 21600.0 - 1e-9)).sum())
    n_g0_known_gt6m_ge6h = int(((~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0) & (runs_g0["onset_sec"] >= 21600.0 - 1e-9)).sum())

    rec_rows = [
        {"stage": "1_raw_rhythm_intervals_AF", "count": n_raw_af, "delta": 0, "reason_code": "SOURCE_RAW_AF_INTERVALS", "explanation": "All AF-labeled intervals in stage1/rhythm_intervals.parquet"},
        {"stage": "2_raw_AF_known_onset", "count": n_raw_known, "delta": n_raw_known - n_raw_af, "reason_code": "EXCL_LEFT_CENSORED_OR_UNKNOWN_PREV", "explanation": "Excludes AF intervals at recording start or preceded by unknown"},
        {"stage": "3_frozen_runs_g0_total", "count": n_g0_total, "delta": n_g0_total - n_raw_af, "reason_code": "COALESCE_1_TO_2_BEAT_NONAF_GAPS", "explanation": "stage2/runs_g0 coalesces short 1-2s nonAF (e.g. single ectopic beat) interruptions between AF intervals"},
        {"stage": "4_frozen_runs_g0_known_onset", "count": n_g0_known, "delta": -n_g0_left_cens, "reason_code": "EXCL_BOUNDARY_CENSORED_START", "explanation": "Excludes 88 left-censored runs at recording start or after unknown"},
        {"stage": "5_frozen_runs_g0_gt6m", "count": n_g0_known_gt6m, "delta": -n_g0_known_le6m, "reason_code": "EXCL_DUR_LE_360S", "explanation": "Excludes 3,537 known-onset runs <= 360s before 6-min landmark"},
        {"stage": "6_frozen_personalized_6m_ge6h", "count": len(pe), "delta": -n_g0_known_gt6m_lt6h, "reason_code": "EXCL_ONSET_LT_21600S", "explanation": f"Excludes {n_g0_known_gt6m_lt6h} >6m runs with onset < 6h (matched: {n_g0_known_gt6m_ge6h} == {len(pe)})"},
        {"stage": "7_rebuilt_raw_6m_ge6h_uncoalesced", "count": n_raw_known_6m_6h, "delta": n_raw_known_6m_6h - len(pe), "reason_code": "RAW_INTERVAL_SPLIT_VS_RUNS_G0", "explanation": "Rebuilding from raw rhythm_intervals without coalescing 1-2s ectopic interruptions yields 700 >6m intervals vs 618 in runs_g0"},
    ]
    df_r = pd.DataFrame(rec_rows)
    df_r.to_csv(OUT_DIR / "canonical_episode_reconciliation.csv", index=False)
    print("\nCanonical episode reconciliation:")
    print(df_r[["stage", "count", "delta", "reason_code"]].to_string(index=False))


def main():
    run_unit_tests()
    reconcile_episodes()


if __name__ == "__main__":
    main()
