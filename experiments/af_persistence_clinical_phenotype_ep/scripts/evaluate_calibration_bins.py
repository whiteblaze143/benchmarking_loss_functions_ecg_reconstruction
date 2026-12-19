"""Compute aggregate calibration bins from patient-held-out predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from fit_fixed_baseline import baseline, baseline_episodes, evaluate, parent
from fit_matched_baseline_rolling import KEY, ARMS_MATCHED, merge_dynamic

ROOT = Path(__file__).resolve().parents[1]
EDGES = np.array([0., .25, .5, .75, 1.])


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"))
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    fixed = baseline_episodes(pd.concat([holter, zenodo], ignore_index=True), include_rolling=True)
    rolling = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = merge_dynamic(fixed.dropna(subset=["rolling_burden", "rolling_density"]), rolling)
    sample = data[data.baseline_hours == 48].sort_values(KEY).reset_index(drop=True)
    arms = {name: ARMS_MATCHED[name] for name in ("B03", "B14", "B16")}
    scores = []
    predictions, _ = evaluate(sample, "internal_patient_grouped_cv", 48, scores, [],
                              arms=arms, pairs={}, bootstrap=False, calibration=True)
    reference = pd.read_csv(ROOT / "results/matched_baseline_rolling_scores.csv")
    reference = reference[(reference.baseline_hours == 48) & (reference.comparison_population == "fixed_vs_rolling") &
                          (reference.validation == "internal_patient_grouped_cv")].set_index("arm")
    for row in scores:
        for metric in ("auroc", "brier", "mean_obs", "mean_pred", "cal_in_large", "cal_logit_int", "cal_slope"):
            np.testing.assert_allclose(row[metric], reference.loc[row["arm"], metric], atol=1e-10)
    time = sample.remaining_sec.to_numpy()
    event = sample.terminated.to_numpy()
    patient = sample.patient_id.to_numpy()
    _, target, weight = parent.corrected_ipcw_B_numpy(time, event, parent.HORIZON)
    patient_rows = [np.flatnonzero(patient == p) for p in np.unique(patient)]
    rng = np.random.default_rng(2026)
    draws = [np.concatenate([patient_rows[j] for j in rng.integers(len(patient_rows), size=len(patient_rows))])
             for _ in range(2200)]
    rows = []
    for arm, prob in predictions.items():
        bin_id = np.clip(np.searchsorted(EDGES, prob, side="right") - 1, 0, len(EDGES)-2)
        for b in range(len(EDGES)-1):
            idx = np.flatnonzero(bin_id == b)
            n_patients = len(np.unique(patient[idx]))
            row = dict(arm=arm, lower_edge=EDGES[b], upper_edge=EDGES[b+1],
                       episodes=len(idx), patients=n_patients, known_outcomes=int(np.sum(weight[idx] > 0)))
            if n_patients < 5 or weight[idx].sum() <= 0:
                row.update(status="insufficient_support", mean_pred=np.nan, mean_obs=np.nan,
                           lower=np.nan, upper=np.nan, valid_bootstrap=0)
            else:
                means = []
                for draw in draws:
                    _, y, w = parent.corrected_ipcw_B_numpy(time[draw], event[draw], parent.HORIZON)
                    mask = bin_id[draw] == b
                    if w[mask].sum() > 0:
                        means.append(np.average(y[mask], weights=w[mask]))
                limits = np.quantile(means, [.025, .975]) if len(means) >= 1980 else [np.nan, np.nan]
                row.update(status="exploratory", mean_pred=np.average(prob[idx], weights=weight[idx]),
                           mean_obs=np.average(target[idx], weights=weight[idx]), lower=limits[0], upper=limits[1],
                           valid_bootstrap=len(means))
            rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "results/calibration_bins_48h.csv", index=False)


if __name__ == "__main__":
    main()
