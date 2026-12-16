"""Matched density additions to fixed-baseline AF histories."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

from audit_fixed_baseline import KEY, WINDOWS, baseline, history_at_cutoff, parent
from macro_bootstrap import paired_macro_bootstrap

BURDEN = ["base_burden"]
CONVENTIONAL = BURDEN + ["base_log_runs", "base_log_exact_duration"]
HISTORY = ["base_resolved", "base_empirical", "base_eb"]
DENSITY = ["base_density"]
ARMS = {
    "B00": [], "B01": BURDEN, "B02": DENSITY, "B03": BURDEN + DENSITY,
    "B04": ["base_log_runs"], "B05": ["base_log_exact_duration"],
    "B06": CONVENTIONAL, "B07": CONVENTIONAL + DENSITY,
    "B08": ["base_resolved"], "B09": ["base_empirical"], "B10": ["base_eb"],
    "B11": BURDEN + HISTORY, "B12": BURDEN + HISTORY + DENSITY,
    "B13": CONVENTIONAL + HISTORY, "B14": CONVENTIONAL + HISTORY + DENSITY,
}
PAIRS = {"B03": "B01", "B07": "B06", "B12": "B11", "B14": "B13"}


def beta_binomial_prior(training):
    records = training.drop_duplicates(["patient_id", "record"])
    records = records[records.base_resolved > 0]
    if records.empty:
        return np.ones(2), "fixed_beta_for_empty_history"
    weights = 1 / records.groupby("patient_id").patient_id.transform("size").to_numpy()
    s, n = records.base_terminated.to_numpy(), records.base_resolved.to_numpy()

    def loss(log_params):
        a, b = np.exp(log_params)
        return -np.dot(weights, betaln(a + s, b + n - s) - betaln(a, b))

    bounds = [(-4.6, 4.6)] * 2
    fit = minimize(loss, [0.0, 0.0], method="L-BFGS-B", bounds=bounds)
    if not fit.success:
        raise RuntimeError(f"Beta-binomial prior optimization failed: {fit.message}")
    return np.exp(fit.x), "patient_balanced_training_record_mle"


def baseline_episodes(intervals, include_rolling=False):
    rows = []
    for (cohort, patient, record_id), raw in intervals.groupby(KEY, sort=True):
        record = baseline.collapse_adjacent_intervals(raw)
        start, end = record.start_sec.min(), record.end_sec.max()
        runs = baseline.extract_full_af_runs(record)
        for hours in WINDOWS:
            duration = hours * 3600
            cutoff = start + duration
            if end <= cutoff:
                continue
            targets = [run for run in runs if run["pre_rhythm"] == "nonAF"
                       and run["onset_sec"] > cutoff + 1e-6 and run["dur_sec"] > 360]
            if not targets:
                continue
            af, nonaf, unknown, spans, _ = baseline.clip_window_intervals(record, start, cutoff)
            if unknown / duration > 0.05 + 1e-9 or not 0 < af < duration:
                continue
            merged = baseline.merge_intervals(spans)
            density = baseline.exact_density(merged, duration)
            if not np.isfinite(density):
                continue
            history = history_at_cutoff(runs, cutoff)
            terminated = history["resolved_termination"]
            resolved = terminated + history["resolved_nontermination"]
            for run in targets:
                rolling = {}
                if include_rolling:
                    onset = run["onset_sec"]
                    roll_af, _, roll_unknown, roll_spans, _ = baseline.clip_window_intervals(
                        record, onset - duration, onset)
                    if roll_unknown / duration <= 0.05 + 1e-9 and 0 < roll_af < duration:
                        rolling = dict(rolling_burden=roll_af / duration,
                                       rolling_density=baseline.exact_density(
                                           baseline.merge_intervals(roll_spans), duration))
                rows.append(dict(
                    baseline_hours=hours, cohort=cohort, patient_id=f"{cohort}:{patient}", record=record_id,
                    onset_sec=run["onset_sec"], remaining_sec=run["dur_sec"] - 360,
                    terminated=int(run["post_rhythm"] == "nonAF"),
                    base_burden=af / duration, base_density=density, base_log_runs=np.log1p(len(merged)),
                    base_log_exact_duration=np.log1p(history["mean_exact_duration_sec"]),
                    base_resolved=resolved, base_terminated=terminated,
                    base_empirical=terminated / resolved if resolved else np.nan,
                    f4_n_prior_resolved_60m=resolved, f4_n_prior_term_60m=terminated,
                    **rolling,
                ))
    return pd.DataFrame(rows)


def splits(data, mode):
    if mode == "LOCO":
        return [(np.flatnonzero(data.cohort != cohort), np.flatnonzero(data.cohort == cohort))
                for cohort in sorted(data.cohort.unique())]
    event = (data.terminated == 1) & (data.remaining_sec <= parent.HORIZON)
    return list(parent.StratifiedGroupKFold(n_splits=5).split(data, event, data.patient_id))


def bootstrap_difference(data, strata, comparison, reference, metric_idx, delta):
    """Resample paired fixed predictions, recomputing censoring weights per stratum."""
    time, event = data.remaining_sec.to_numpy(), data.terminated.to_numpy()

    def score(idx, _stratum):
        _, target, weight = parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)
        if len(np.unique(target[weight > 0])) < 2:
            return np.nan
        return (parent.fast_weighted_auroc_and_briers(target, weight, comparison[idx])[metric_idx]
                - parent.fast_weighted_auroc_and_briers(target, weight, reference[idx])[metric_idx])

    repetitions = 2200
    point, lo, hi, _, valid = paired_macro_bootstrap(
        strata, data.patient_id.to_numpy(), score, repetitions=repetitions)
    np.testing.assert_allclose(delta, point, rtol=0, atol=1e-12)
    return dict(lower=lo, upper=hi, valid_bootstrap=valid, invalid_bootstrap=repetitions - valid)


def evaluate(data, mode, hours, rows, contrasts, *, arms=ARMS, pairs=PAIRS,
             bootstrap=True, calibration=False):
    external = mode == "LOCO"
    strata = data.cohort.to_numpy() if external else np.zeros(len(data), dtype=int)
    time, event = data.remaining_sec.to_numpy(), data.terminated.to_numpy()
    evaluation = {}
    for label in np.unique(strata):
        idx = np.flatnonzero(strata == label)
        _, target, weight = parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)
        if len(np.unique(target[weight > 0])) < 2:
            return
        evaluation[label] = idx, target, weight
    predictions = {arm: np.full(len(data), np.nan) for arm in arms}
    prior_modes = set()
    for train_idx, test_idx in splits(data, mode):
        train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
        assert set(train.patient_id).isdisjoint(test.patient_id)
        (alpha, beta), prior_mode = beta_binomial_prior(train)
        prior_modes.add(prior_mode)
        for frame in (train, test):
            frame["base_eb"] = (alpha + frame.base_terminated) / (alpha + beta + frame.base_resolved)
        for arm, features in arms.items():
            # An entirely missing history feature has no training-fold information.
            columns = [name for name in features if name == "eb_prior_prob_60m" or train[name].notna().any()]
            state = parent.fit_model_state("M03_RegDiscreteLogit", train, columns,
                                           seed=2026, device="cpu", horizon=parent.HORIZON)
            predictions[arm][test_idx], _ = parent.predict_model_state(state, test)
    metrics = {}
    for arm, probability in predictions.items():
        if not np.isfinite(probability).all():
            raise ValueError(f"Incomplete held-out predictions for {arm}")
        fold_scores = [parent.fast_weighted_auroc_and_briers(target, weight, probability[idx])[:2]
                       for idx, target, weight in evaluation.values()]
        auc, brier = np.mean(fold_scores, axis=0)
        metrics[arm] = auc, brier
        calibration_summary = {}
        if calibration:
            values = [parent.eval_cal(target, weight, probability[idx])
                      for idx, target, weight in evaluation.values()]
            for name in values[0]:
                estimates = np.array([value[name] for value in values])
                calibration_summary[name] = np.mean(estimates) if np.isfinite(estimates).all() else np.nan
        rows.append(dict(baseline_hours=hours, validation=mode, arm=arm, episodes=len(data),
                         patients=data.patient_id.nunique(), cohorts=data.cohort.nunique(),
                         prior_modes="|".join(sorted(prior_modes)), auroc=auc, brier=brier,
                         **calibration_summary))
    for comparison, reference in pairs.items():
        for metric_idx, metric in enumerate(("auroc", "brier")):
            delta = metrics[comparison][metric_idx] - metrics[reference][metric_idx]
            contrast = dict(baseline_hours=hours, validation=mode, episodes=len(data),
                            patients=data.patient_id.nunique(), reference=reference,
                            comparison=comparison, metric=metric, delta=delta)
            if bootstrap and hours in (24, 48, 72):
                contrast.update(bootstrap_difference(
                    data, strata, predictions[comparison], predictions[reference], metric_idx, delta))
            contrasts.append(contrast)
    return predictions, metrics


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    eligible = baseline_episodes(pd.concat([holter, zenodo], ignore_index=True))
    rows, contrasts = [], []
    for hours, data in eligible.groupby("baseline_hours"):
        if data.patient_id.nunique() >= 5:
            evaluate(data, "internal_patient_grouped_cv", hours, rows, contrasts)
            if data.cohort.nunique() > 1:
                evaluate(data, "LOCO", hours, rows, contrasts)
        print(f"Verified fixed-baseline evaluation at {hours}h", flush=True)
    output = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(rows).to_csv(output / "fixed_baseline_prediction.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "fixed_baseline_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
