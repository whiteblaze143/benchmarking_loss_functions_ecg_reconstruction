"""Evaluate direct and empirical duration baselines on matched prior-history rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index

from run_matched import HORIZONS, KEY, OUTCOME, evaluate, prepare, splits
from ambulatory_prior_episode_ablation import FROZEN, TOL, WINDOW


def conditional_risk(train, test):
    edges = np.unique(np.quantile(train.prior_last_sec, [.25, .5, .75]))
    train_bin = np.searchsorted(edges, train.prior_last_sec)
    test_bin = np.searchsorted(edges, test.prior_last_sec)
    result = np.empty((len(test), len(HORIZONS)))
    for label in np.unique(test_bin):
        context = train[train_bin == label]
        assert len(context) > 0
        km = KaplanMeierFitter().fit(context.duration, context.terminated)
        result[test_bin == label] = 1 - km.predict(HORIZONS).to_numpy()
    return result


def historical_median(frame):
    ledger = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    completed = (~ledger.boundary_censored_start & ~ledger.boundary_censored_end
                 & ledger.next_rhythm_class.ne("UNKNOWN"))
    groups = dict(tuple(ledger[completed].groupby(["cohort", "record"])))
    medians = []
    for row in frame.itertuples():
        history = groups[row.cohort, row.record]
        durations = history.loc[history.onset_sec.ge(row.end - WINDOW)
                                & history.offset_sec.le(row.end - TOL), "dur_sec"]
        assert len(durations) == row.prior_count
        medians.append(durations.median())
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data = prepare()
    data.loc[data.prior_available.eq(1), "historical_median"] = historical_median(
        data[data.prior_available.eq(1)])
    rows = []
    probabilities = []
    for protocol, split, mask in splits(data):
        if protocol == "legacy_grouped":
            grouped_train, grouped_test = data[~mask], data[mask]
            assert set(grouped_train.patient).isdisjoint(grouped_test.patient)
            for cohort, held_out in grouped_test.groupby("cohort"):
                context = grouped_train[grouped_train.cohort.eq(cohort)]
                km = KaplanMeierFitter().fit(context.duration, context.terminated)
                output = held_out[KEY + OUTCOME].assign(
                    protocol=protocol, split=split, model="CohortKaplanMeier", spec="null", population="all")
                risk = 1 - km.predict(HORIZONS).to_numpy()
                output[[f"risk_{t}" for t in HORIZONS.astype(int)]] = np.broadcast_to(risk, (len(output), len(risk)))
                probabilities.append(output)
        frame = data[data.prior_available.eq(1)]
        train, test = frame[~mask.loc[frame.index]], frame[mask.loc[frame.index]]
        assert set(train.patient).isdisjoint(test.patient)
        for model, predicted in [
            ("previous_duration", test.prior_last_sec),
            ("within_history_median_duration", test.historical_median),
            ("training_median_completed_duration",
             np.repeat(train.loc[train.terminated, "duration"].median(), len(test))),
        ]:
            rows.append(test[KEY + OUTCOME].assign(protocol=protocol, split=split, model=model,
                                                   predicted_seconds=predicted))
        output = test[KEY + OUTCOME].assign(protocol=protocol, split=split,
                                            model="conditional_KM", spec="previous_duration",
                                            population="complete_previous")
        output[[f"risk_{t}" for t in HORIZONS.astype(int)]] = conditional_risk(train, test)
        probabilities.append(output)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_parquet(out / "duration_predictions.parquet", index=False)
    scores = []
    for (protocol, model), group in predictions.groupby(["protocol", "model"]):
        for cohort, subset in [("Pooled", group), *group.groupby("cohort")]:
            observed = subset[subset.terminated]
            scores.append(dict(protocol=protocol, model=model, cohort=cohort, episodes=len(subset),
                               patients=subset.patient.nunique(), observed_offsets=len(observed),
                               observed_only_median_absolute_error_seconds=np.median(
                                   np.abs(observed.duration - observed.predicted_seconds)),
                               pooled_harrell_c=(concordance_index(subset.duration, subset.predicted_seconds,
                                                                   subset.terminated)
                                                 if model != "training_median_completed_duration" else np.nan),
                               constant_within_split=(model == "training_median_completed_duration")))
    pd.DataFrame(scores).to_csv(out / "duration_heuristic_scores.csv", index=False)
    result = pd.concat(probabilities, ignore_index=True)
    result.to_parquet(out / "held_out_predictions.parquet", index=False)
    evaluate(result).to_csv(out / "benchmark_survival.csv", index=False)


if __name__ == "__main__":
    main()
