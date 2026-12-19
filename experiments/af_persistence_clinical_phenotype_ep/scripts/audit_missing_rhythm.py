"""Reconstruct paired burden and density under historical missing-rhythm scenarios."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_fixed_baseline import baseline, parent

WINDOW = 48 * 3600
CAPS = (10, 30, 60, 120, 300, 900, None)


def measures(record, onset):
    start = onset - WINDOW
    clipped = record[(record.end_sec > start) & (record.start_sec < onset)].copy()
    clipped["s"] = clipped.start_sec.clip(lower=start) - start
    clipped["e"] = clipped.end_sec.clip(upper=onset) - start
    clipped = clipped[clipped.e > clipped.s].reset_index(drop=True)
    if clipped.empty or not np.isclose((clipped.e - clipped.s).sum(), WINDOW, atol=1e-4, rtol=0):
        raise ValueError("Rhythm intervals do not cover the complete window")
    if not np.allclose(clipped.s.iloc[1:].to_numpy(), clipped.e.iloc[:-1].to_numpy(), atol=1e-5, rtol=0):
        raise ValueError("Rhythm intervals overlap or contain unrecorded gaps")
    af = [(r.s, r.e) for r in clipped.itertuples() if r.rhythm == "AF"]
    unknown = [(r.s, r.e) for r in clipped.itertuples() if r.rhythm == "unknown"]
    bridge = af.copy()
    for i in range(1, len(clipped) - 1):
        current = clipped.iloc[i]
        if (current.rhythm == "unknown" and current.e - current.s <= 300 + 1e-9
                and clipped.iloc[i - 1].rhythm == "AF" and clipped.iloc[i + 1].rhythm == "AF"):
            bridge.append((current.s, current.e))
    unknown_sec = sum(b - a for a, b in unknown)
    total_af = sum(b - a for a, b in af)
    known_concat = baseline.compute_known_concat_density(record, start, onset)

    def calculate(spans):
        merged = baseline.merge_intervals(spans)
        burden = sum(b - a for a, b in merged) / WINDOW
        density = baseline.exact_density(merged, WINDOW) if 0 < burden < 1 else np.nan
        return burden, density

    nonaf = calculate(af)
    as_af = calculate(af + unknown)
    bridged = calculate(bridge)
    known_burden = total_af / (WINDOW - unknown_sec) if unknown_sec < WINDOW else np.nan
    return dict(M1=nonaf, M2=as_af, M3=bridged, M4=(known_burden, known_concat),
                M6=(known_burden, nonaf[1])), unknown_sec, max((b - a for a, b in unknown), default=0)


def fit_scenario(data):
    sample = data.dropna(subset=["burden", "density"]).copy()
    sample["T"] = sample.remaining_sec.clip(lower=1e-3)
    sample["E"] = sample.terminated.astype(int)
    sample["d10"], sample["b10"] = sample.density / 0.1, sample.burden / 0.1
    result = parent.fit_cox(sample, ["d10", "b10"], strata_col="cohort", pen=0.01)
    hr, lo, hi, _, _ = parent.ext_term(result[0], "d10") if result else (np.nan,) * 5
    return dict(episodes=len(sample), patients=sample.patient_id.nunique(),
                events=int(sample.E.sum()), hr=hr, lower=lo, upper=hi)


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    records = {key: baseline.collapse_adjacent_intervals(group)
               for key, group in pd.concat([holter, zenodo], ignore_index=True).groupby(["cohort", "patient", "record"])}
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    eligible = manifest[manifest.has_len_48h & (manifest.unk_frac_48h <= 0.10 + 1e-9)]
    observations = []
    for row in eligible.itertuples():
        record = records[(row.cohort, row.raw_patient, row.record)]
        features, unknown, longest = measures(record, row.onset_sec)
        for scenario, (burden, density) in features.items():
            observations.append(dict(cohort=row.cohort, patient_id=row.patient_id, onset_sec=row.onset_sec,
                                     record=row.record, scenario=scenario, burden=burden, density=density,
                                     unknown_fraction=unknown / WINDOW, max_unknown=longest,
                                     remaining_sec=row.remaining_sec, terminated=row.terminated))
    data = pd.DataFrame(observations)
    summary = []
    for coverage in (0.90, 0.95, 1 - 40 / 1440, 0.99, 1.0):
        for cap in CAPS:
            sample = data[data.unknown_fraction <= 1 - coverage + 1e-9]
            if cap is not None:
                sample = sample[sample.max_unknown <= cap + 1e-9]
            for scenario, group in sample.groupby("scenario"):
                result = fit_scenario(group)
                summary.append(dict(coverage=coverage, max_gap_sec=cap if cap is not None else "none",
                                    scenario=scenario, all_eligible_episodes=len(group),
                                    defined_density=int(group.density.notna().sum()),
                                    median_burden=group.burden.median(), median_density=group.density.median(),
                                    **result))
    paired = data[data.unknown_fraction <= 0.05 + 1e-9].pivot(
        index=["cohort", "patient_id", "record", "onset_sec"], columns="scenario", values="burden")
    paired["M3_minus_M1"] = paired.M3 - paired.M1
    results = [dict(metric="eligible_95pct", value=len(paired)),
               dict(metric="positive_bridge_burden", value=int((paired.M3_minus_M1 > 1e-12).sum())),
               dict(metric="mean_bridge_burden_increase", value=paired.M3_minus_M1.mean()),
               dict(metric="max_bridge_burden_increase", value=paired.M3_minus_M1.max())]
    primary = data[(data.unknown_fraction <= 0.05 + 1e-9) & (data.max_unknown <= 300 + 1e-9)]
    ids = ["cohort", "patient_id", "record", "onset_sec"]
    density = primary.pivot(index=ids, columns="scenario", values="density")
    matched_keys = density.dropna(subset=["M1", "M2", "M3", "M4", "M6"]).reset_index()[ids]
    matched = primary.merge(matched_keys, on=ids, validate="many_to_one")
    paired_results = [dict(scenario=name, **fit_scenario(group)) for name, group in matched.groupby("scenario")]
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(paired_results).to_csv(out / "missing_rhythm_matched_cox.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "missing_rhythm_sensitivity.csv", index=False)
    pd.DataFrame(results).to_csv(out / "missing_rhythm_bridge_audit.csv", index=False)


if __name__ == "__main__":
    main()
