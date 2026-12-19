"""Compare rolling and fixed-baseline AF summaries on identical target episodes."""
from pathlib import Path

from itertools import combinations

import numpy as np
import pandas as pd

from fit_fixed_baseline import (
    ARMS, BURDEN, CONVENTIONAL, DENSITY, HISTORY, baseline,
    baseline_episodes, bootstrap_difference, evaluate, parent,
)

KEY = ["cohort", "patient_id", "record", "onset_sec"]
DYNAMIC = parent.LOCKED_ARMS["A5_ConvHistory_Pers"]
ROLLING = ["rolling_burden", "rolling_density"]
ARMS_MATCHED = {
    "B03": ARMS["B03"], "B14": ARMS["B14"],
    "B15": DYNAMIC, "B16": ROLLING,
    "B17": parent.LOCKED_ARMS["A3_ConvHistory"],
    "B18": parent.LOCKED_ARMS["A3_ConvHistory"] + ["rolling_density"],
    "B19": DYNAMIC + BURDEN, "B20": DYNAMIC + BURDEN + DENSITY,
    "B21": DYNAMIC + HISTORY, "B22": DYNAMIC + HISTORY + DENSITY,
    "B23": DYNAMIC + CONVENTIONAL, "B24": DYNAMIC + CONVENTIONAL + DENSITY,
    "B25": DYNAMIC + CONVENTIONAL + HISTORY + DENSITY + ["rolling_density"],
    "fixed_density_rolling_burden": DENSITY + ROLLING[:1],
    "rolling_density_fixed_burden": BURDEN + ROLLING[1:],
    "both_burdens_both_densities": ARMS["B03"] + ROLLING,
}
PAIRS_MATCHED = {"B16": "B03", "B18": "B17", "B20": "B19", "B22": "B21", "B24": "B23"}


def merge_dynamic(fixed, rolling):
    dynamic = [column for column in DYNAMIC if column not in ("eb_prior_prob_60m", "w6h_burden")]
    retired = ["f4_n_prior_term_60m", "f4_n_prior_resolved_60m"]
    needed = KEY + ["remaining_sec", "terminated", "burden_full_6h"] + dynamic
    merged = fixed.drop(columns=retired).merge(
        rolling[needed], on=KEY, validate="many_to_one", suffixes=("", "_rolling"))
    np.testing.assert_allclose(merged.remaining_sec, merged.remaining_sec_rolling, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(merged.terminated, merged.terminated_rolling)
    return merged.rename(columns={"burden_full_6h": "w6h_burden"})


def common_targets(data):
    selected = data[data.baseline_hours.isin([24, 48, 72])]
    wide = selected.groupby(KEY).baseline_hours.agg(["nunique", "size"])
    shared = wide[(wide["nunique"] == 3) & (wide["size"] == 3)].reset_index()[KEY]
    return selected.merge(shared, on=KEY, validate="many_to_one").sort_values(KEY).reset_index(drop=True)


def compare_baseline_lengths(fits):
    rows = []
    for mode, windows in fits.items():
        for (reference, ref_fit), (comparison, comp_fit) in combinations(sorted(windows.items()), 2):
            ref_data, (ref_prob, ref_metrics) = ref_fit
            comp_data, (comp_prob, comp_metrics) = comp_fit
            pd.testing.assert_frame_equal(ref_data[KEY], comp_data[KEY])
            np.testing.assert_array_equal(ref_data.terminated, comp_data.terminated)
            np.testing.assert_allclose(ref_data.remaining_sec, comp_data.remaining_sec, rtol=0, atol=1e-9)
            strata = ref_data.cohort.to_numpy() if mode == "LOCO" else np.zeros(len(ref_data), dtype=int)
            for model in ("B13", "B14"):
                for index, metric in enumerate(("auroc", "brier")):
                    delta = comp_metrics[model][index] - ref_metrics[model][index]
                    rows.append(dict(
                        validation=mode, arm=model, reference_hours=reference, comparison_hours=comparison,
                        episodes=len(ref_data), patients=ref_data.patient_id.nunique(), metric=metric, delta=delta,
                        **bootstrap_difference(ref_data, strata, comp_prob[model], ref_prob[model], index, delta),
                    ))
    return rows


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    fixed = baseline_episodes(pd.concat([holter, zenodo], ignore_index=True), include_rolling=True)
    rolling = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    matched = merge_dynamic(fixed.dropna(subset=ROLLING), rolling).sort_values(KEY).reset_index(drop=True)
    common = common_targets(fixed)
    outputs, contrasts, support = [], [], []
    shared_fits = {}
    for comparison, eligible, arms, pairs in [
        ("fixed_vs_rolling", matched, ARMS_MATCHED, PAIRS_MATCHED),
        ("common_after_72h", common, {"B13": ARMS["B13"], "B14": ARMS["B14"]}, {"B14": "B13"}),
    ]:
        for hours, initial in fixed.groupby("baseline_hours"):
            if comparison == "common_after_72h" and hours not in (24, 48, 72):
                continue
            target = eligible[eligible.baseline_hours == hours].reset_index(drop=True)
            support.append(dict(comparison=comparison, baseline_hours=hours,
                                fixed_episodes=len(initial), eligible_episodes=len(target),
                                eligible_patients=target.patient_id.nunique(),
                                eligible_cohorts=target.cohort.nunique()))
            results, deltas = [], []
            if target.patient_id.nunique() >= 5:
                modes = ["internal_patient_grouped_cv"]
                if target.cohort.nunique() >= 2:
                    modes.append("LOCO")
                for mode in modes:
                    fitted = evaluate(target, mode, hours, results, deltas, arms=arms, pairs=pairs,
                                      calibration=True)
                    if comparison == "common_after_72h" and fitted is not None:
                        shared_fits.setdefault(mode, {})[hours] = target, fitted
            outputs.extend(dict(comparison_population=comparison, **row) for row in results)
            contrasts.extend(dict(comparison_population=comparison, **row) for row in deltas)
            print(f"Checked {comparison} at {hours}h", flush=True)
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(outputs).to_csv(out / "matched_baseline_rolling_scores.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "matched_baseline_rolling_contrasts.csv", index=False)
    pd.DataFrame(support).to_csv(out / "matched_baseline_rolling_support.csv", index=False)
    pd.DataFrame(compare_baseline_lengths(shared_fits)).to_csv(
        out / "matched_baseline_length_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
