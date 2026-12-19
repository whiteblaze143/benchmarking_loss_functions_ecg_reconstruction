"""Evaluate fixed and rolling prediction by elapsed time after baseline."""
from pathlib import Path

import numpy as np
import pandas as pd

from fit_fixed_baseline import baseline, baseline_episodes, bootstrap_difference, evaluate, parent
from fit_matched_baseline_rolling import KEY, ARMS_MATCHED, merge_dynamic

ROOT = Path(__file__).resolve().parents[1]
BANDS = [("first_6h", 0, 6), ("first_12h", 0, 12), ("first_24h", 0, 24),
         ("24_to_48h", 24, 48), ("beyond_48h", 48, np.inf)]


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"))
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    intervals = pd.concat([holter, zenodo], ignore_index=True)
    starts = intervals.groupby(["cohort", "patient", "record"], as_index=False).start_sec.min()
    starts["patient_id"] = starts.cohort.astype(str) + ":" + starts.patient.astype(str)
    starts = starts.rename(columns={"start_sec": "record_start_sec"})
    fixed = baseline_episodes(intervals, include_rolling=True)
    rolling = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = merge_dynamic(fixed.dropna(subset=["rolling_burden", "rolling_density"]), rolling)
    data = data.merge(starts, on=["cohort", "patient_id", "record"], validate="many_to_one")
    data["elapsed_hours"] = (data.onset_sec - data.record_start_sec) / 3600 - data.baseline_hours
    assert (data.elapsed_hours > 0).all()
    data["elapsed_log_days"] = np.log1p(data.elapsed_hours / 24)
    data["density_elapsed_interaction"] = data.base_density * data.elapsed_log_days
    data["recent_density_deviation"] = data.rolling_density - data.base_density
    data["recent_burden_deviation"] = data.rolling_burden - data.base_burden
    rows, contrasts, full_rows, full_contrasts = [], [], [], []
    for hours in (24, 48, 72):
        sample = data[data.baseline_hours == hours].sort_values(KEY).reset_index(drop=True)
        arms = {name: ARMS_MATCHED[name] for name in ("B03", "B16", "both_burdens_both_densities")}
        arms["fixed_time"] = arms["B03"] + ["elapsed_log_days"]
        arms["fixed_time_interaction"] = arms["fixed_time"] + ["density_elapsed_interaction"]
        arms["fixed_recent_deviation"] = arms["B03"] + ["recent_burden_deviation", "recent_density_deviation"]
        pairs = {"fixed_time_interaction": "fixed_time", "fixed_recent_deviation": "B03"}
        fit = evaluate(sample, "internal_patient_grouped_cv", hours, full_rows, full_contrasts,
                       arms=arms, pairs=pairs, bootstrap=True)
        if fit is None:
            raise RuntimeError(f"No estimable full-sample prediction for {hours} hours")
        predictions, _ = fit
        for name, lower, upper in BANDS:
            idx = np.flatnonzero((sample.elapsed_hours > lower) & (sample.elapsed_hours <= upper))
            subset = sample.iloc[idx]
            time, event = subset.remaining_sec.to_numpy(), subset.terminated.to_numpy()
            if len(subset):
                _, target, weight = parent.corrected_ipcw_B_numpy(time, event, parent.HORIZON)
                n_positive = int(((target == 1) & (weight > 0)).sum())
                n_negative = int(((target == 0) & (weight > 0)).sum())
            else:
                n_positive = n_negative = 0
            # Sparse bands are support counts, not reliable predictive estimates.
            estimable = subset.patient_id.nunique() >= 10 and n_positive >= 10 and n_negative >= 10
            row = dict(baseline_hours=hours, band=name, episodes=len(subset),
                       patients=subset.patient_id.nunique(), cohorts=subset.cohort.nunique(),
                       known_terminations=n_positive, known_nonterminations=n_negative,
                       early_censored=len(subset)-n_positive-n_negative,
                       status="exploratory" if estimable else "insufficient_support")
            for arm, probability in predictions.items():
                if estimable:
                    auc, brier = parent.fast_weighted_auroc_and_briers(target, weight, probability[idx])[:2]
                    row[f"{arm}_auroc"], row[f"{arm}_brier"] = auc, brier
                else:
                    row[f"{arm}_auroc"] = row[f"{arm}_brier"] = np.nan
            rows.append(row)
            if estimable:
                for arm in ("B16", "both_burdens_both_densities"):
                    for metric_idx, metric in enumerate(("auroc", "brier")):
                        delta = row[f"{arm}_{metric}"] - row[f"B03_{metric}"]
                        interval = bootstrap_difference(subset, np.zeros(len(subset), dtype=int),
                                                        predictions[arm][idx], predictions["B03"][idx],
                                                        metric_idx, delta)
                        contrasts.append(dict(baseline_hours=hours, band=name,
                                              episodes=len(subset), patients=subset.patient_id.nunique(),
                                              reference="B03", comparison=arm, metric=metric,
                                              delta=delta, **interval))
        print(f"Completed {hours}-hour baseline", flush=True)
    result = pd.DataFrame(rows)
    for hours in (24, 48, 72):
        counts = result[result.baseline_hours == hours].set_index("band").episodes
        assert counts.first_6h <= counts.first_12h <= counts.first_24h
        assert counts.first_24h + counts.loc["24_to_48h"] + counts.beyond_48h == len(
            data[data.baseline_hours == hours])
    result.to_csv(ROOT / "results/baseline_event_time_sensitivity.csv", index=False)
    pd.DataFrame(contrasts).to_csv(ROOT / "results/baseline_event_time_contrasts.csv", index=False)
    pd.DataFrame(full_rows).to_csv(ROOT / "results/baseline_time_models.csv", index=False)
    pd.DataFrame(full_contrasts).to_csv(ROOT / "results/baseline_time_model_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
