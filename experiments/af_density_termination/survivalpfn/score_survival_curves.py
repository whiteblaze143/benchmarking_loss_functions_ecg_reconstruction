"""Export individual curves and time-to-event scores for the primary model pair."""
import argparse
from pathlib import Path

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sksurv.metrics import concordance_index_ipcw, NoComparablePairException
from sksurv.util import Surv
import torch

from run_matched import (
    HISTORY, KEY, OUTCOME, SurvivalEstimator, prepare, smoke, splits, weight_outcomes,
)

GRID = np.unique(np.r_[0, np.arange(60, 7201, 60), 900, 21600]).astype(np.float32)
IBS_GRID = GRID[(GRID >= 360) & (GRID <= 7200)]


def predict(model, estimator, train, test, columns):
    if model == "Cox":
        fit = CoxPHFitter().fit(train[columns + OUTCOME], "duration", "terminated")
        curves = fit.predict_survival_function(test[columns], times=GRID).to_numpy().T
        medians = fit.predict_median(test[columns]).to_numpy()
    else:
        estimator.fit(X=train[columns].to_numpy(dtype=np.float32),
                      T=train.duration.to_numpy(dtype=np.float32),
                      delta=train.terminated.to_numpy(dtype=np.float32))
        distribution = estimator.predict_event_distribution(test[columns].to_numpy(dtype=np.float32))
        curves = distribution.survival_function(torch.as_tensor(GRID, device=estimator.device)).cpu().numpy()
        medians = distribution.median().cpu().numpy()
    assert curves.shape == (len(test), len(GRID))
    assert np.isfinite(curves).all() and (np.diff(curves, axis=1) <= 1e-6).all()
    return curves, medians


def score(table, curves, train):
    medians = table.predicted_median_seconds
    observed = table.terminated & np.isfinite(medians)
    brier = []
    ongoing = []
    for time in IBS_GRID:
        weighted = weight_outcomes(table, int(time))
        event = weighted.event.to_numpy()
        weight = weighted.weight.to_numpy()
        risk = 1 - curves[:, np.searchsorted(GRID, time)]
        brier.append(np.mean(weight * (risk - event)**2))
        ongoing.append(np.count_nonzero((event == 0) & (weight > 0)))
    assert np.isfinite(brier).all()
    y_test = Surv.from_arrays(table.terminated, table.duration)
    y_train = Surv.from_arrays(train.terminated, train.duration)
    tau = 3600
    # Values after tau do not contribute event weights. Keeping a fixed tau makes
    # fold scores comparable while avoiding poorly supported censoring tails.
    try:
        uno = concordance_index_ipcw(
            y_train, y_test, 1 - curves[:, np.searchsorted(GRID, tau)], tau=tau
        )[0]
    except NoComparablePairException:
        uno = np.nan
    return dict(episodes=len(table), patients=table.patient.nunique(),
                harrell_c_median=concordance_index(table.duration, medians, table.terminated),
                uno_c_at_3600=uno, ibs_360_to_7200=trapezoid(brier, IBS_GRID) / (7200 - 360),
                minimum_ongoing_in_ibs_interval=min(ongoing),
                median_time_error_observed_only=np.median(
                    np.abs(table.loc[observed, "duration"] - medians[observed])),
                finite_median=int(np.isfinite(medians).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    estimator = SurvivalEstimator(device=args.device, model_path=args.checkpoint, calibrate=False)
    smoke(estimator)
    episodes = prepare()
    predictions, metrics = [], []
    for protocol, split, mask in splits(episodes):
        train, test = episodes[~mask], episodes[mask]
        assert set(train.patient).isdisjoint(test.patient)
        for model in ["Cox", "SurvivalPFN"]:
            for spec, columns in [("history", HISTORY), ("history_density", HISTORY + ["density"])]:
                curves, medians = predict(model, estimator, train, test, columns)
                result = test[KEY + OUTCOME].assign(protocol=protocol, split=split, model=model,
                                                    spec=spec, predicted_median_seconds=medians,
                                                    survival=curves.tolist())
                predictions.append(result)
                metrics.append(dict(protocol=protocol, split=split, model=model, spec=spec,
                                    **score(result, curves, train)))
                print(protocol, split, model, spec, flush=True)
    pd.concat(predictions, ignore_index=True).to_parquet(args.out / "survival_curves.parquet", index=False)
    pd.DataFrame({"seconds": GRID}).to_csv(args.out / "survival_curve_grid.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.out / "time_to_event_metrics.csv", index=False)


if __name__ == "__main__":
    main()
