"""Matched prediction arms separating history depth and resolved outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_fixed_baseline import baseline
from macro_bootstrap import paired_macro_bootstrap
from replay_predictive_uncertainty import parent

T0 = parent.LOCKED_ARMS["A3_ConvHistory"]
ARMS = {
    "T0_conventional": T0,
    "T1_recorded_history": T0 + ["log_history_hours"],
    "T2_prior_eligible": T0 + ["log_history_hours", "prior_eligible_count"],
    "T3_resolved_count": T0 + ["log_history_hours", "prior_eligible_count", "f4_n_prior_resolved_60m"],
    "T4_prior_outcomes": T0 + ["log_history_hours", "prior_eligible_count",
                                "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "eb_prior_prob_60m"],
}


def count_prior_eligible(runs, onset, landmark=360):
    cutoff = onset + landmark
    return sum(run["pre_rhythm"] == "nonAF" and run["onset_sec"] < onset
               and min(run["offset_sec"], cutoff) - run["onset_sec"] > landmark
               for run in runs)


def enrich(data, intervals):
    groups = {key: baseline.extract_full_af_runs(baseline.collapse_adjacent_intervals(group))
              for key, group in intervals.groupby(["cohort", "patient", "record"], sort=True)}
    counts = [count_prior_eligible(groups[(r.cohort, r.raw_patient, r.record)], r.onset_sec)
              for r in data.itertuples()]
    out = data.copy()
    out["prior_eligible_count"] = counts
    out["log_history_hours"] = np.log1p(out.obs_hist_len_hr + 0.1)
    out["w6h_burden"] = out.burden_full_6h
    out["w6h_density_fill"] = out.density_strict100_6h
    if (out.prior_eligible_count < out.f4_n_prior_resolved_60m).any():
        raise ValueError("Resolved prior outcomes exceed the observed eligible history")
    return out


def score(data, predictions, mode, metric_index=0):
    strata = data.cohort.to_numpy() if mode == "LOCO" else np.zeros(len(data), dtype=int)
    time = data.remaining_sec.clip(lower=1e-3).to_numpy(float)
    event = data.terminated.to_numpy(int)
    def one(idx, _):
        _, y, w = parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)
        if len(np.unique(y[w > 0])) < 2:
            return np.nan
        return parent.fast_weighted_auroc_and_briers(y, w, predictions[idx])[metric_index]
    values = [one(np.flatnonzero(strata == cohort), 0) for cohort in np.unique(strata)]
    return float(np.mean(values)) if np.isfinite(values).all() else np.nan


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    source = pd.concat([holter, zenodo], ignore_index=True)
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = enrich(data[data.is_strict_6h_manifest].reset_index(drop=True), source)
    rows, deltas = [], []
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        for mode in ("LOCO", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"):
            predictions = {arm: parent.eval_cv_predictions(data, model, cols, mode)
                           for arm, cols in ARMS.items()}
            estimates = {arm: score(data, pred, mode) for arm, pred in predictions.items()}
            if not np.isfinite(list(estimates.values())).all():
                raise ValueError("One or more cohorts have undefined AUROC")
            briers = {arm: score(data, pred, mode, metric_index=1) for arm, pred in predictions.items()}
            for arm, auc in estimates.items():
                rows.append(dict(model=model, validation=mode, arm=arm, episodes=len(data),
                                 patients=data.patient_id.nunique(), auroc=auc, brier=briers[arm],
                                 aggregation="cohort_macro" if mode == "LOCO" else "episode_pooled"))
            strata = data.cohort.to_numpy() if mode == "LOCO" else np.zeros(len(data), dtype=int)
            time, event = data.remaining_sec.clip(lower=1e-3).to_numpy(float), data.terminated.to_numpy(int)

            for metric_index, metric_name, values in [(0, "auroc", estimates), (1, "brier", briers)]:
                def difference(idx, _):
                    _, y, w = parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)
                    if len(np.unique(y[w > 0])) < 2:
                        return np.nan
                    metric = parent.fast_weighted_auroc_and_briers
                    return (metric(y, w, predictions["T4_prior_outcomes"][idx])[metric_index]
                            - metric(y, w, predictions["T3_resolved_count"][idx])[metric_index])

                point, lo, hi, direction, valid = paired_macro_bootstrap(
                    strata, data.patient_id.to_numpy(), difference, repetitions=2200)
                np.testing.assert_allclose(point, values["T4_prior_outcomes"] - values["T3_resolved_count"],
                                           atol=1e-12, rtol=0)
                deltas.append(dict(model=model, validation=mode, contrast="T4_minus_T3", metric=metric_name,
                                   delta=point, lower=lo, upper=hi, direction_proportion=direction,
                                   valid=valid, invalid=2200 - valid, uncertainty="fixed_heldout_predictions"))
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(rows).to_csv(out / "history_depth_prediction.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "history_depth_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
