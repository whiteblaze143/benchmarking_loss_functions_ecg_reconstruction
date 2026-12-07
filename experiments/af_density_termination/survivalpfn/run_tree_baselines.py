"""Train additional matched tree and elastic-net survival comparators."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import norm
from lifelines import CoxPHFitter
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
import xgboost as xgb

from neural_baselines import NEURAL_GRID, neural_risk
from run_matched import HORIZONS, KEY, OUTCOME, PRIOR, SPECS, evaluate, prepare, splits, weight_outcomes


GRID = {
    "SplineCox": [0.01, 0.1],
    "CoxNet": [0.005, 0.02],
    "RandomSurvivalForest": [8, 20],
    "GradientBoostingSurvival": [1, 2],
    "XGBoostAFT": [1, 2],
    "XGBoostClassifier": [1, 2],
    "CatBoostClassifier": [2, 3],
}
CLASSIFIERS = {"XGBoostClassifier", "CatBoostClassifier"}


def risk_at(model, setting, train, test, columns, times):
    if model in NEURAL_GRID:
        return neural_risk(model, setting, train, test, columns, times)
    x = train[columns]
    z = test[columns]
    if model in CLASSIFIERS:
        rows = []
        for t in times:
            labeled = weight_outcomes(train, t).query("weight > 0")
            if labeled.event.nunique() < 2:
                rows.append(np.full(len(test), labeled.event.mean()))
                continue
            if model == "XGBoostClassifier":
                fit = xgb.XGBClassifier(max_depth=setting, n_estimators=100, n_jobs=4,
                                        learning_rate=0.05, random_state=388)
            else:
                fit = CatBoostClassifier(depth=setting, iterations=100, learning_rate=0.05,
                                         thread_count=4, random_seed=388, verbose=False,
                                         allow_writing_files=False)
            fit.fit(labeled[columns], labeled.event, sample_weight=labeled.weight)
            if model == "CatBoostClassifier":
                prediction = fit.predict_proba(z, thread_count=4)
            else:
                prediction = fit.predict_proba(z)
            rows.append(prediction[:, 1])
        return np.column_stack(rows)
    if model == "SplineCox":
        terms = [f"cr({column}, df=3, constraints='center')"
                 if x[column].nunique() > 6 else column for column in columns]
        fit = CoxPHFitter(penalizer=setting).fit(
            train[columns + OUTCOME], duration_col="duration", event_col="terminated",
            formula=" + ".join(terms))
        return 1 - fit.predict_survival_function(z, times=times).to_numpy().T
    if model == "XGBoostAFT":
        matrix = xgb.DMatrix(x, nthread=4)
        matrix.set_float_info("label_lower_bound", train.duration.to_numpy())
        matrix.set_float_info("label_upper_bound", train.duration.where(train.terminated, np.inf).to_numpy())
        fit = xgb.train({"objective": "survival:aft", "aft_loss_distribution": "normal",
                         "aft_loss_distribution_scale": 1, "max_depth": setting, "eta": 0.05,
                         "nthread": 4, "seed": 388}, matrix, num_boost_round=100)
        location = fit.predict(xgb.DMatrix(z, nthread=4), output_margin=True)
        return norm.cdf(np.log(times)[None, :] - location[:, None])
    y = Surv.from_arrays(train.terminated, train.duration)
    if model == "CoxNet":
        scaler = StandardScaler().fit(x)
        x, z = scaler.transform(x), scaler.transform(z)
        fit = CoxnetSurvivalAnalysis(alphas=[setting], l1_ratio=0.5, fit_baseline_model=True)
    elif model == "RandomSurvivalForest":
        fit = RandomSurvivalForest(n_estimators=100, min_samples_leaf=setting, n_jobs=4,
                                   random_state=388)
    else:
        fit = GradientBoostingSurvivalAnalysis(n_estimators=100, max_depth=setting,
                                               learning_rate=0.05, random_state=388)
    fit.fit(x, y)
    curves = fit.predict_survival_function(z)
    return 1 - np.vstack([curve(np.minimum(times, curve.domain[1])) for curve in curves])


def select(model, train, columns):
    candidates = []
    horizon = np.array([3600])
    for setting in (GRID | NEURAL_GRID)[model]:
        losses = []
        for development, validation in GroupKFold(3).split(train, groups=train.patient):
            test = train.iloc[validation]
            score = weight_outcomes(test, 3600)
            risk = risk_at(model, setting, train.iloc[development], test, columns, horizon)[:, 0]
            losses.append(np.mean(score.weight.to_numpy() * (risk - score.event.to_numpy()) ** 2))
        candidates.append((np.mean(losses), setting))
    return min(candidates)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = prepare()
    output = []
    for protocol, split, mask in splits(frame):
        path = args.out / f"{protocol}_{split}.parquet"
        if path.is_file():
            output.append(pd.read_parquet(path))
            print("Loaded complete split", protocol, split, flush=True)
            continue
        completed_split = []
        for population in ("all", "complete_previous"):
            eligible = frame if population == "all" else frame[frame.prior_available.eq(1)]
            train, test = eligible[~mask.loc[eligible.index]], eligible[mask.loc[eligible.index]]
            assert set(train.patient).isdisjoint(test.patient)
            for model in (NEURAL_GRID if args.neural else GRID):
                for spec, columns in SPECS.items():
                    if population == "all" and PRIOR in columns:
                        continue
                    setting = select(model, train, columns)
                    risk = risk_at(model, setting, train, test, columns, HORIZONS)
                    assert np.isfinite(risk).all() and ((risk >= 0) & (risk <= 1)).all()
                    rows = test[KEY + OUTCOME].assign(protocol=protocol, split=split, model=model,
                                                     spec=spec, population=population, setting=setting)
                    rows[[f"risk_{t}" for t in HORIZONS.astype(int)]] = risk
                    completed_split.append(rows)
                    print(protocol, split, population, model, spec, setting, flush=True)
        completed_split = pd.concat(completed_split, ignore_index=True)
        temporary = path.with_suffix(".tmp")
        completed_split.to_parquet(temporary, index=False)
        temporary.replace(path)
        output.append(completed_split)
    predictions = pd.concat(output, ignore_index=True)
    predictions.to_parquet(args.out / "held_out_predictions.parquet", index=False)
    scores = evaluate(predictions)
    is_classifier = scores.model.isin(CLASSIFIERS)
    scores[is_classifier].to_csv(args.out / "benchmark_classification.csv", index=False)
    scores[~is_classifier].to_csv(args.out / "benchmark_survival.csv", index=False)


if __name__ == "__main__":
    main()
