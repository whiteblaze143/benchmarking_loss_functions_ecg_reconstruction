"""Evaluate Cox models with coefficients that can change at six and 30 minutes."""
import argparse
from pathlib import Path

from lifelines import CoxPHFitter
import numpy as np
import pandas as pd

from run_matched import HISTORY, HORIZONS, KEY, OUTCOME, evaluate, prepare, splits

BREAKS = (0, 360, 1800, np.inf)


def predict(train, test, columns):
    hazard = np.zeros((len(test), len(HORIZONS)))
    coefficients = []
    for start, stop in zip(BREAKS, BREAKS[1:]):
        risk_set = train.loc[train.duration.gt(start), columns + OUTCOME].copy()
        risk_set["terminated"] &= risk_set.duration.le(stop)
        risk_set["duration"] = risk_set.duration.clip(upper=stop) - start
        fit = CoxPHFitter(penalizer=0.001).fit(risk_set, "duration", "terminated")
        baseline = fit.baseline_cumulative_hazard_.iloc[:, 0]
        time = np.clip(HORIZONS - start, 0, stop - start)
        index = np.searchsorted(baseline.index.to_numpy(), time, side="right")
        hazard += fit.predict_partial_hazard(test[columns]).to_numpy()[:, None] * np.r_[
            0, baseline.to_numpy()][index]
        coefficients.extend(dict(interval_start=start, interval_end=stop,
                                 covariate=covariate, coefficient=value,
                                 training_at_risk=len(risk_set), training_events=risk_set.terminated.sum())
                            for covariate, value in fit.params_.items())
    risk = -np.expm1(-hazard)
    assert np.isfinite(risk).all() and (np.diff(risk, axis=1) >= -1e-9).all()
    return risk, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = prepare()
    estimates, predictions = [], []
    for protocol, split, mask in splits(frame):
        train, test = frame[~mask], frame[mask]
        assert set(train.patient).isdisjoint(test.patient)
        for spec, columns in [("history", HISTORY), ("history_density", HISTORY + ["density"])]:
            risk, terms = predict(train, test, columns)
            for term in terms:
                estimates.append(dict(protocol=protocol, split=split, spec=spec, **term))
            result = test[KEY + OUTCOME].assign(protocol=protocol, split=split, model="PiecewiseCox",
                                                spec=spec, population="all")
            result[[f"risk_{int(t)}" for t in HORIZONS]] = risk
            predictions.append(result)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_parquet(args.out / "held_out_predictions.parquet", index=False)
    pd.DataFrame(estimates).to_csv(args.out / "piecewise_coefficients.csv", index=False)
    scores = evaluate(predictions)
    scores.to_csv(args.out / "benchmark_survival.csv", index=False)
    labels = ["protocol", "cohort", "horizon"]
    changes = scores.pivot(index=labels, columns="spec", values=["auc", "brier"])
    changes = pd.DataFrame({
        "delta_auc": changes.auc.history_density - changes.auc.history,
        "brier_improvement": changes.brier.history - changes.brier.history_density,
    })
    changes.to_csv(args.out / "density_incremental_value.csv")


if __name__ == "__main__":
    main()
