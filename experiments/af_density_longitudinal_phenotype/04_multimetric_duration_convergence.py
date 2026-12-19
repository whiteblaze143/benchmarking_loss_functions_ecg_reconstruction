"""Exploratory shifted-window AF-density convergence across monitoring duration."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
spec = importlib.util.spec_from_file_location("multimetric", ROOT / "experiments/af_density_longitudinal_phenotype/03_multimetric_independent_window.py")
multimetric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multimetric)

HORIZONS = (6, 12, 24, 36, 48, 72, 96, 120, 144)
COVERAGE = (1.0, 0.99, 0.9722, 0.95)
GAP_CAPS = (None, 10.0, 3.0, 2.0)
BOOTSTRAPS = 1000
SEED = 20261219


def regimes():
    yield ("strict", 1.0, None, None)
    for coverage in COVERAGE[1:]:
        for fill in ("unknown_as_nonAF", "unknown_as_AF"):
            for cap in GAP_CAPS:
                name = f"cov{int(round(coverage*10000)):04d}_{fill}_{'nogap' if cap is None else f'gap{int(cap)}s'}"
                yield name, coverage, fill, cap


def patient_summaries():
    df = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    out = []
    for patient, g in df.groupby("patient", sort=True):
        g = g.reset_index(drop=True)
        record_end = float(g.end_sec.iloc[-1])
        for h in HORIZONS:
            duration = h * 3600.0
            ref_cache = {fill: multimetric.one_window(g, 0.0, record_end, fill)
                         for fill in (None, "unknown_as_nonAF", "unknown_as_AF")}
            starts = (np.arange(0.0, record_end - duration + 1e-5, 3600.0)
                      if record_end + 1e-5 >= duration else np.array([], dtype=float))
            cache = {fill: [] for fill in (None, "unknown_as_nonAF", "unknown_as_AF")}
            # Per-start state and density are computed once per unknown handling.
            for start in starts:
                for fill in cache:
                    cache[fill].append(multimetric.one_window(g, float(start), duration, fill))

            for regime, min_coverage, fill, gap_cap in regimes():
                use_fill = fill
                reference = ref_cache[use_fill]
                ref_coverage = reference["coverage"]
                ref_gap = reference["max_unknown_gap_sec"]
                ref_pass = ref_coverage >= min_coverage - 1e-10 and (
                    gap_cap is None or ref_gap <= gap_cap + 1e-8)
                ref_state = reference["state"] if ref_pass else "insufficient_coverage"
                ref_density = reference["metrics"]["charitos_density"] if ref_pass else np.nan
                placements, defined, ceiling = [], [], []
                signed_errors, abs_errors = [], []
                states = []
                for j, start in enumerate(starts):
                    raw = cache[use_fill][j]
                    # Coverage and gap eligibility are always measured on the
                    # unmended annotation timeline, not on the imputed state.
                    if use_fill is None:
                        raw = cache[None][j]
                    coverage = cache[None][j]["coverage"]
                    max_gap = cache[None][j]["max_unknown_gap_sec"]
                    ok = coverage >= min_coverage - 1e-10 and (
                        gap_cap is None or max_gap <= gap_cap + 1e-8)
                    state = raw["state"] if ok else "insufficient_coverage"
                    density = raw["metrics"]["charitos_density"] if ok else np.nan
                    states.append(state)
                    if ok:
                        placements.append((float(start / 3600), state, density))
                        if np.isfinite(density):
                            defined.append((float(start / 3600), density, state))
                            ceiling.append(float(density >= 1 - 1e-8))
                            if ref_pass and np.isfinite(ref_density):
                                signed_errors.append(float(density - ref_density))
                                abs_errors.append(float(abs(density - ref_density)))

                density_values = np.asarray([v[1] for v in defined], float)
                eligible_states = [state for _, state, _ in placements]
                ref_compare = np.isfinite(ref_density)
                state_agree = [float(state == ref_state) for _, state, _ in placements] if ref_pass else []
                defined_agree = [float((state == "mixed_AF") == (ref_state == "mixed_AF"))
                                 for _, state, _ in placements] if ref_pass else []
                out.append({
                    "patient": patient, "horizon_h": h, "regime": regime,
                    "reference_coverage": ref_coverage,
                    "reference_pass": bool(ref_pass), "reference_state": ref_state,
                    "reference_density": ref_density,
                    "reference_density_defined": bool(ref_pass and ref_compare),
                    "n_candidate_starts": len(starts), "n_eligible_starts": len(placements),
                    "n_defined_density_starts": len(defined),
                    "n_undefined_eligible_starts": len(placements) - len(defined),
                    "n_ceiling_density_starts": int(sum(ceiling)),
                    "n_no_af_starts": int(sum(s == "no_AF" for s in eligible_states)),
                    "n_continuous_af_starts": int(sum(s == "continuous_AF" for s in eligible_states)),
                    "n_mixed_af_starts": int(sum(s == "mixed_AF" for s in eligible_states)),
                    "first_density": defined[0][1] if defined and defined[0][0] == 0 else np.nan,
                    "median_start_density": float(np.median(density_values)) if len(density_values) else np.nan,
                    "placement_range": float(np.ptp(density_values)) if len(density_values) >= 2 else np.nan,
                    "median_abs_error_vs_full_record": float(np.median(abs_errors)) if abs_errors else np.nan,
                    "mean_abs_error_vs_full_record": float(np.mean(abs_errors)) if abs_errors else np.nan,
                    "median_signed_error_vs_full_record": float(np.median(signed_errors)) if signed_errors else np.nan,
                    "first_abs_error_vs_full_record": (abs(defined[0][1] - ref_density)
                                                        if defined and defined[0][0] == 0 and np.isfinite(ref_density) else np.nan),
                    "prop_start_states_matching_reference": float(np.mean(state_agree)) if state_agree else np.nan,
                    "prop_defined_status_matching_reference": float(np.mean(defined_agree)) if defined_agree else np.nan,
                    "defined_status_changed_across_starts": bool(len(set(s for _, s, _ in placements)) > 1),
                    "n_density_pairs_vs_reference": len(abs_errors),
                })
    frame = pd.DataFrame(out)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(PRIVATE / "duration_convergence_patient_summaries_private.parquet", index=False)
    return frame


def bootstrap_ci(values, statistic, rng):
    values = np.asarray(values)
    if len(values) < 3:
        return np.nan, np.nan
    draws = [statistic(values[rng.integers(0, len(values), len(values))])
             for _ in range(BOOTSTRAPS)]
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def summarize(frame):
    rng = np.random.default_rng(SEED)
    rows = []
    for (h, regime), x in frame.groupby(["horizon_h", "regime"], sort=True):
        ref = x[x.reference_pass]
        err = x[x.n_density_pairs_vs_reference > 0]
        compare = x[x.reference_density_defined & x.median_start_density.notna()]
        n_eff_placements = (err.n_eligible_starts.sum() ** 2 / np.square(err.n_eligible_starts).sum()
                            if np.square(err.n_eligible_starts).sum() > 0 else np.nan)
        n_eff_defined = (err.n_defined_density_starts.sum() ** 2 / np.square(err.n_defined_density_starts).sum()
                         if np.square(err.n_defined_density_starts).sum() > 0 else np.nan)
        rho = (float(spearmanr(compare.reference_density, compare.median_start_density).statistic)
               if len(compare) >= 3 and np.ptp(compare.reference_density) and np.ptp(compare.median_start_density) else np.nan)
        boot_rng = np.random.default_rng(SEED + int(h * 10) + len(regime))
        rho_ci = (np.nan, np.nan)
        if len(compare) >= 3:
            pairs = compare[["reference_density", "median_start_density"]].to_numpy(float)
            vals = []
            for _ in range(BOOTSTRAPS):
                sample = pairs[boot_rng.integers(0, len(pairs), len(pairs))]
                if np.ptp(sample[:, 0]) and np.ptp(sample[:, 1]):
                    vals.append(float(spearmanr(sample[:, 0], sample[:, 1]).statistic))
            if vals:
                rho_ci = float(np.quantile(vals, .025)), float(np.quantile(vals, .975))
        first = x[x.first_density.notna() & x.reference_density_defined]
        first_rho = (float(spearmanr(first.reference_density, first.first_density).statistic)
                     if len(first) >= 3 and np.ptp(first.reference_density) and np.ptp(first.first_density) else np.nan)
        first_rho_ci = (np.nan, np.nan)
        if len(first) >= 3:
            pairs = first[["reference_density", "first_density"]].to_numpy(float)
            vals = []
            for _ in range(BOOTSTRAPS):
                sample = pairs[boot_rng.integers(0, len(pairs), len(pairs))]
                if np.ptp(sample[:, 0]) and np.ptp(sample[:, 1]):
                    vals.append(float(spearmanr(sample[:, 0], sample[:, 1]).statistic))
            if vals:
                first_rho_ci = float(np.quantile(vals, .025)), float(np.quantile(vals, .975))
        row = {"horizon_h": h, "regime": regime,
               "n_records": len(x), "n_reference_eligible": int(x.reference_pass.sum()),
               "n_reference_density_defined": int(x.reference_density_defined.sum()),
               "n_patients_with_density_error": len(err),
               "n_candidate_placements": int(x.n_candidate_starts.sum()),
               "n_eligible_placements": int(x.n_eligible_starts.sum()),
               "n_defined_placements": int(x.n_defined_density_starts.sum()),
               "n_effective_patients_by_placement_contribution": n_eff_placements,
               "n_effective_patients_by_defined_placement_contribution": n_eff_defined,
               "median_patient_placement_range": float(x.placement_range.median()),
               "n_patients_with_start_dependent_status": int(x.defined_status_changed_across_starts.sum()),
               "patient_mean_undefined_fraction": float(np.mean([
                   (r.n_undefined_eligible_starts / r.n_eligible_starts)
                   for r in x.itertuples(index=False) if r.n_eligible_starts > 0])),
               "patient_mean_no_af_fraction": float(np.mean([
                   (r.n_no_af_starts / r.n_eligible_starts)
                   for r in x.itertuples(index=False) if r.n_eligible_starts > 0])),
               "patient_mean_continuous_af_fraction": float(np.mean([
                   (r.n_continuous_af_starts / r.n_eligible_starts)
                   for r in x.itertuples(index=False) if r.n_eligible_starts > 0])),
               "patient_mean_mixed_af_fraction": float(np.mean([
                   (r.n_mixed_af_starts / r.n_eligible_starts)
                   for r in x.itertuples(index=False) if r.n_eligible_starts > 0])),
               "patient_mean_ceiling_fraction": float(np.mean([
                   (r.n_ceiling_density_starts / r.n_defined_density_starts)
                   for r in x.itertuples(index=False) if r.n_defined_density_starts > 0])),
               "median_patient_median_abs_error": float(err.median_abs_error_vs_full_record.median()) if len(err) else np.nan,
               "median_patient_median_abs_error_ci_low": np.nan,
               "median_patient_median_abs_error_ci_high": np.nan,
               "median_patient_mean_abs_error": float(err.mean_abs_error_vs_full_record.median()) if len(err) else np.nan,
               "median_patient_mean_abs_error_ci_low": np.nan,
               "median_patient_mean_abs_error_ci_high": np.nan,
               "median_patient_placement_range_ci_low": np.nan,
               "median_patient_placement_range_ci_high": np.nan,
               "spearman_reference_vs_median_start_density": rho,
               "spearman_ci_low": rho_ci[0], "spearman_ci_high": rho_ci[1],
               "n_patients_first_window_vs_reference": len(first),
               "first_window_spearman_vs_reference": first_rho,
               "first_window_spearman_ci_low": first_rho_ci[0],
               "first_window_spearman_ci_high": first_rho_ci[1],
               "first_window_median_abs_error": float(x.first_abs_error_vs_full_record.median()),
               "first_window_mean_abs_error": float(x.first_abs_error_vs_full_record.mean()),
               "reference_status_agreement_patient_mean": float(x.prop_start_states_matching_reference.mean()),
               "defined_status_agreement_patient_mean": float(x.prop_defined_status_matching_reference.mean())}
        if len(err) >= 3:
            row["median_patient_median_abs_error_ci_low"], row["median_patient_median_abs_error_ci_high"] = bootstrap_ci(err.median_abs_error_vs_full_record, np.median, boot_rng)
            row["median_patient_mean_abs_error_ci_low"], row["median_patient_mean_abs_error_ci_high"] = bootstrap_ci(err.mean_abs_error_vs_full_record, np.median, boot_rng)
        ranges = x.placement_range.dropna().to_numpy(float)
        if len(ranges) >= 3:
            row["median_patient_placement_range_ci_low"], row["median_patient_placement_range_ci_high"] = bootstrap_ci(ranges, np.median, boot_rng)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    frame = (pd.read_parquet(PRIVATE / "duration_convergence_patient_summaries_private.parquet")
             if args.summarize_only else patient_summaries())
    result = summarize(frame)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "zenodo_duration_convergence_multimetric.csv", index=False)
    print(result[result.regime.isin(["strict", "cov9500_unknown_as_nonAF_nogap", "cov9500_unknown_as_AF_nogap"])]
          [["horizon_h", "regime", "n_reference_density_defined", "n_patients_with_density_error",
            "median_patient_median_abs_error", "spearman_reference_vs_median_start_density",
            "median_patient_placement_range", "n_effective_patients_by_placement_contribution"]].to_string(index=False))


if __name__ == "__main__":
    main()
