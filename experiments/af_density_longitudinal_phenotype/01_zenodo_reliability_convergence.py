#!/home/mithunmanivannan/.venv/bin/python3
"""Exploratory Zenodo v6 independent-window reliability and duration convergence.

Uses the existing viability-audit timeline built with the confirmed
AF_annotation mapping (0=non-AF, 1=AF), one-based QRS samples,
and a 10-second maximum RR interval. Unknown intervals remain explicit. Strict
complete-coverage results are primary; 95%-coverage unknown-as-state analyses
are imputation sensitivities, not bounds.

Patient-level window rows are written only outside Git. Aggregate tables contain
no patient or recording identifiers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
LOCAL = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

HORIZONS_RELIABILITY = (6, 12, 24, 48, 72)
HORIZONS_CONVERGENCE = (6, 12, 24, 36, 48, 72, 96, 120, 144)
BOOTSTRAPS = 2000
SEED = 20261217
TOL = 1e-4


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    spans = sorted((float(a), float(b)) for a, b in spans if b > a + 1e-9)
    out: list[list[float]] = []
    for a, b in spans:
        if out and a <= out[-1][1] + 1e-7:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def density_and_burden(spans: list[tuple[float, float]], duration: float):
    af_s = sum(b - a for a, b in spans)
    burden = af_s / duration
    if burden <= 0 or burden >= 1:
        return burden, np.nan
    d = float(exact_density(spans, duration))
    if not np.isfinite(d) or d < -1e-8 or d > 1 + 1e-8:
        raise ValueError(f"Invalid density {d}")
    return burden, min(1.0, max(0.0, d))


def window_stats(rows, patient_col="patient"):
    """Absolute-agreement one-way random-effects ICC for paired windows."""
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 3:
        return None
    n, k = x.shape
    means = x.mean(axis=1)
    grand = x.mean()
    msb = k * np.square(means - grand).sum() / (n - 1)
    msw = np.square(x - means[:, None]).sum() / (n * (k - 1))
    denom = msb + (k - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else np.nan
    diff = x[:, 1] - x[:, 0]
    rho = float(spearmanr(x[:, 0], x[:, 1]).statistic) if np.ptp(x[:, 0]) and np.ptp(x[:, 1]) else np.nan
    sd_diff = float(np.std(diff, ddof=1))
    return {
        "n_patients": n,
        "n_pairs": n,
        "icc1_1": float(icc),
        "within_window_sd": float(np.sqrt(msw)),
        "between_variance_raw": float((msb - msw) / k),
        "spearman_rho": rho,
        "ba_mean_difference_second_minus_first": float(np.mean(diff)),
        "ba_lower_loa": float(np.mean(diff) - 1.96 * sd_diff),
        "ba_upper_loa": float(np.mean(diff) + 1.96 * sd_diff),
    }


def get_window(g, start, duration, fill):
    end = start + duration
    af, nonaf, unknown = [], [], []
    for row in g.itertuples(index=False):
        a = max(start, float(row.start_sec))
        b = min(end, float(row.end_sec))
        if b <= a:
            continue
        target = row.rhythm
        span = (a - start, b - start)
        if target == "AF":
            af.append(span)
        elif target == "nonAF":
            nonaf.append(span)
        else:
            unknown.append(span)
    unknown_s = sum(b - a for a, b in unknown)
    coverage = max(0.0, min(1.0, 1.0 - unknown_s / duration))
    if fill == "unknown_as_nonAF":
        selected = af
    elif fill == "unknown_as_AF":
        selected = af + unknown
    else:
        if unknown_s > TOL:
            return coverage, np.nan, np.nan
        selected = af
    burden, density = density_and_burden(merge_spans(selected), duration)
    return coverage, burden, density


def load_timelines():
    df = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    people = {}
    audits = []
    for patient, g in df.groupby("patient", sort=True):
        g = g.reset_index(drop=True)
        starts = g.start_sec.to_numpy(float)
        ends = g.end_sec.to_numpy(float)
        if abs(starts[0]) > TOL or np.any(np.abs(starts[1:] - ends[:-1]) > TOL):
            raise ValueError(f"Timeline does not form a continuous partition for {patient}")
        duration = float(ends[-1])
        if np.any(ends <= starts):
            raise ValueError(f"Non-positive interval for {patient}")
        if not np.allclose(g.dur_sec.to_numpy(float), ends - starts, rtol=0, atol=TOL):
            raise ValueError(f"Stored interval durations disagree for {patient}")
        if not set(g.rhythm.unique()).issubset({"AF", "nonAF", "unknown"}):
            raise ValueError(f"Unexpected rhythm state for {patient}")
        people[patient] = (g, duration)
        audits.append(duration)
    if len(people) != 39:
        raise ValueError(f"Expected 39 Zenodo records; found {len(people)}")
    return people, audits


def summarize_reliability(people):
    flows = []
    results = []
    private_rows = []
    rng = np.random.default_rng(SEED)
    for horizon_h in HORIZONS_RELIABILITY:
        duration = horizon_h * 3600.0
        for regime, fill in (("strict_complete", "strict"),
                             ("95pct_unknown_as_nonAF", "unknown_as_nonAF"),
                             ("95pct_unknown_as_AF", "unknown_as_AF")):
            first_pair_density, first_pair_burden = [], []
            valid_windows = defined_windows = ceiling_windows = candidate_windows = 0
            patient_with_pair = set()
            for patient, (g, rec_duration) in people.items():
                n_windows = int(np.floor((rec_duration - duration + TOL) / duration)) + 1
                candidate_windows += max(0, n_windows)
                by_idx = {}
                for j in range(max(0, n_windows)):
                    cov, burden, den = get_window(g, j * duration, duration, fill)
                    if regime == "strict_complete" and cov < 1 - 1e-10:
                        burden = den = np.nan
                    elif regime != "strict_complete" and cov < 0.95 - 1e-10:
                        burden = den = np.nan
                    else:
                        valid_windows += 1
                        if np.isfinite(den):
                            defined_windows += 1
                            ceiling_windows += int(abs(den - 1.0) <= 1e-8)
                    by_idx[j] = (cov, burden, den)
                    private_rows.append({"patient": patient, "horizon_h": horizon_h,
                                         "window_index": j, "coverage": cov,
                                         "regime": regime, "burden": burden,
                                         "density": den, "placement": "disjoint"})
                for j in range(max(0, n_windows - 1)):
                    a, b = by_idx[j], by_idx[j + 1]
                    if all(np.isfinite(v[2]) for v in (a, b)):
                        first_pair_density.append((patient, a[2], b[2]))
                        first_pair_burden.append((patient, a[1], b[1]))
                        patient_with_pair.add(patient)
                        break
            flows.append({"horizon_h": horizon_h, "regime": regime,
                          "candidate_windows": candidate_windows,
                          "coverage_pass_windows": valid_windows,
                          "density_defined_windows": defined_windows,
                          "density_ceiling_windows": ceiling_windows,
                          "patients_with_adjacent_pair": len(patient_with_pair)})
            for metric, pairs in (("density", first_pair_density), ("burden", first_pair_burden)):
                pairs = np.asarray([[x[1], x[2]] for x in pairs], float)
                point = window_stats(pairs)
                row = {"horizon_h": horizon_h, "regime": regime, "metric": metric,
                       "n_patients": len(pairs), "status": "estimable" if point else "not_estimable"}
                if point:
                    row.update(point)
                    boot = {k: [] for k in ("icc1_1", "within_window_sd", "ba_mean_difference_second_minus_first", "spearman_rho")}
                    for _ in range(BOOTSTRAPS):
                        sample = pairs[rng.integers(0, len(pairs), len(pairs))]
                        est = window_stats(sample)
                        if est:
                            for k in boot:
                                if np.isfinite(est[k]):
                                    boot[k].append(est[k])
                    for k, v in boot.items():
                        row[f"{k}_ci_low"] = float(np.quantile(v, .025)) if v else np.nan
                        row[f"{k}_ci_high"] = float(np.quantile(v, .975)) if v else np.nan
                results.append(row)
    LOCAL.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(private_rows).to_parquet(LOCAL / "reliability_windows_private.parquet", index=False)
    return pd.DataFrame(flows), pd.DataFrame(results)


def summarize_convergence(people):
    rows = []
    reference_rows = []
    private_rows = []
    for regime, fill in (("strict_complete", "strict"),
                         ("95pct_unknown_as_nonAF", "unknown_as_nonAF"),
                         ("95pct_unknown_as_AF", "unknown_as_AF")):
        refs = {}
        for patient, (g, rec_duration) in people.items():
            cov, burden, density = get_window(g, 0.0, rec_duration, fill)
            if regime == "strict_complete" and cov < 1 - 1e-10:
                continue
            if regime != "strict_complete" and cov < .95 - 1e-10:
                continue
            if np.isfinite(density):
                refs[patient] = density
        reference_rows.append({"regime": regime, "n_full_record_defined": len(refs),
                               "full_record_median_coverage": float(np.median([
                                   get_window(people[p][0], 0.0, people[p][1], fill)[0] for p in refs])) if refs else np.nan})
        for horizon_h in HORIZONS_CONVERGENCE:
            duration = horizon_h * 3600.0
            patient_errors = []
            placement_ranges = []
            first_vs_last = []
            placements_total = density_defined = 0
            for patient, (g, rec_duration) in people.items():
                if rec_duration + TOL < duration:
                    continue
                n_start = int(np.floor((rec_duration - duration + TOL) / 3600.0)) + 1
                vals = []
                first = last = np.nan
                for j in range(max(0, n_start)):
                    cov, burden, den = get_window(g, j * 3600.0, duration, fill)
                    if regime == "strict_complete" and cov < 1 - 1e-10:
                        den = np.nan
                    elif regime != "strict_complete" and cov < .95 - 1e-10:
                        den = np.nan
                    placements_total += 1
                    private_rows.append({"patient": patient, "horizon_h": horizon_h,
                                         "start_h": j, "coverage": cov, "regime": regime,
                                         "density": den, "placement": "hourly_sliding"})
                    if np.isfinite(den):
                        vals.append(den); density_defined += 1
                        if j == 0:
                            first = den
                        last = den
                if len(vals) >= 2:
                    placement_ranges.append(float(max(vals) - min(vals)))
                    if np.isfinite(first) and np.isfinite(last):
                        first_vs_last.append((first, last))
                if patient in refs and np.isfinite(first):
                    patient_errors.append((first, refs[patient]))
            err = np.asarray([[x[0] - x[1]] for x in patient_errors], float).ravel()
            pair = np.asarray(patient_errors, float)
            rho = (float(spearmanr(pair[:, 0], pair[:, 1]).statistic)
                   if len(pair) >= 3 and np.ptp(pair[:, 0]) and np.ptp(pair[:, 1]) else np.nan)
            fl = np.asarray(first_vs_last, float)
            range_arr = np.asarray(placement_ranges, float)
            boot_rng = np.random.default_rng(SEED + horizon_h * 100 + len(regime))

            def bootstrap_interval(values, statistic):
                values = np.asarray(values, float)
                if len(values) < 3:
                    return (np.nan, np.nan)
                boot = [statistic(values[boot_rng.integers(0, len(values), len(values))])
                        for _ in range(BOOTSTRAPS)]
                return (float(np.quantile(boot, .025)), float(np.quantile(boot, .975)))

            def spearman_stat(sample):
                return (float(spearmanr(sample[:, 0], sample[:, 1]).statistic)
                        if len(sample) >= 3 and np.ptp(sample[:, 0]) and np.ptp(sample[:, 1]) else np.nan)

            abs_err = np.abs(err)
            med_range_ci = bootstrap_interval(range_arr, np.median)
            p90_range_ci = bootstrap_interval(range_arr, lambda x: np.quantile(x, .9))
            med_abs_error_ci = bootstrap_interval(abs_err, np.median)
            mean_abs_error_ci = bootstrap_interval(abs_err, np.mean)
            mean_error_ci = bootstrap_interval(err, np.mean)
            rho_ci = bootstrap_interval(pair, spearman_stat) if len(pair) >= 3 else (np.nan, np.nan)
            rows.append({
                "horizon_h": horizon_h, "regime": regime,
                "n_candidate_placements": placements_total,
                "n_density_defined_placements": density_defined,
                "n_patients_with_2plus_defined_placements": len(placement_ranges),
                "median_within_patient_placement_range": float(np.median(range_arr)) if len(range_arr) else np.nan,
                "median_within_patient_placement_range_ci_low": med_range_ci[0],
                "median_within_patient_placement_range_ci_high": med_range_ci[1],
                "p90_within_patient_placement_range": float(np.quantile(range_arr, .9)) if len(range_arr) else np.nan,
                "p90_within_patient_placement_range_ci_low": p90_range_ci[0],
                "p90_within_patient_placement_range_ci_high": p90_range_ci[1],
                "n_patients_first_window_vs_full_record": len(patient_errors),
                "first_vs_full_record_mean_error": float(np.mean(err)) if len(err) else np.nan,
                "first_vs_full_record_mean_error_ci_low": mean_error_ci[0],
                "first_vs_full_record_mean_error_ci_high": mean_error_ci[1],
                "first_vs_full_record_median_absolute_error": float(np.median(np.abs(err))) if len(err) else np.nan,
                "first_vs_full_record_median_absolute_error_ci_low": med_abs_error_ci[0],
                "first_vs_full_record_median_absolute_error_ci_high": med_abs_error_ci[1],
                "first_vs_full_record_mean_absolute_error": float(np.mean(np.abs(err))) if len(err) else np.nan,
                "first_vs_full_record_mean_absolute_error_ci_low": mean_abs_error_ci[0],
                "first_vs_full_record_mean_absolute_error_ci_high": mean_abs_error_ci[1],
                "first_vs_full_record_spearman": rho,
                "first_vs_full_record_spearman_ci_low": rho_ci[0],
                "first_vs_full_record_spearman_ci_high": rho_ci[1],
                "n_patients_first_vs_last_placement": len(fl),
                "median_abs_first_last_placement_difference": float(np.median(np.abs(fl[:, 1]-fl[:, 0]))) if len(fl) else np.nan,
            })
    LOCAL.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(private_rows).to_parquet(LOCAL / "convergence_windows_private.parquet", index=False)
    return pd.DataFrame(rows), pd.DataFrame(reference_rows)


def main():
    people, durations = load_timelines()
    flows, reliability = summarize_reliability(people)
    convergence, references = summarize_convergence(people)
    out = ROOT / "experiments/af_density_longitudinal_phenotype/results"
    out.mkdir(parents=True, exist_ok=True)
    flows.to_csv(out / "zenodo_reliability_flow.csv", index=False)
    reliability.to_csv(out / "zenodo_reliability_summary.csv", index=False)
    convergence.to_csv(out / "zenodo_convergence_summary.csv", index=False)
    references.to_csv(out / "zenodo_full_record_reference_support.csv", index=False)
    print(f"records={len(people)}; duration_h_min={min(durations)/3600:.2f}; duration_h_median={np.median(durations)/3600:.2f}; duration_h_max={max(durations)/3600:.2f}")
    print("Reliability flow (aggregate):")
    print(flows.to_string(index=False))
    print("Reliability estimates (aggregate):")
    print(reliability.to_string(index=False))
    print("Full-record reference support:")
    print(references.to_string(index=False))
    print("Convergence (aggregate):")
    print(convergence.to_string(index=False))


if __name__ == "__main__":
    main()
