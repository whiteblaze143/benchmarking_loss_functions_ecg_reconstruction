"""Compare fixed ways of adding pre-onset AF density at the one-hour horizon."""
from concurrent.futures import ProcessPoolExecutor

from sklearn.ensemble import HistGradientBoostingClassifier
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

import numpy as np
import pandas as pd

from ambulatory_prediction_metrics import metric_rows, prediction_metrics
from external_validation import d, evaluate, paired_delta, tables, weight_outcomes

HORIZON = 3600
HISTORY = ["burden", "log_runs", "log_recency"]
FORMULAS = {
    "history": " + ".join(HISTORY),
    "linear_density": " + ".join(HISTORY + ["density"]),
    "quadratic_density": " + ".join(HISTORY + ["density", "I(density ** 2)"]),
    "density_by_burden": " + ".join(HISTORY + ["density", "density:burden"]),
}
COMPARISONS = {
    "linear_density": ("history",),
    "quadratic_density": ("history", "linear_density"),
    "density_by_burden": ("history", "linear_density"),
    "tree_density": ("tree_history",),
}


def predict(train, test, cohort_intercepts):
    outcomes = train.event
    weights = train.weight
    predictions = {}
    for name, terms in FORMULAS.items():
        formula = "event ~ " + ("C(cohort) + " if cohort_intercepts else "") + terms
        fit = smf.glm(formula, train, family=Binomial(), freq_weights=weights).fit()
        if not fit.converged:
            raise RuntimeError(f"{name} failed to converge")
        predictions[name] = fit.predict(test).to_numpy()
    for name, columns in (("tree_history", HISTORY), ("tree_density", HISTORY + ["density"])):
        # Fixed shallow tree settings for both arms. No tuning on the holdouts.
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=5, min_samples_leaf=30,
            l2_regularization=1, early_stopping=False, random_state=388,
        )
        model.fit(train[columns], outcomes, sample_weight=weights)
        predictions[name] = model.predict_proba(test[columns])[:, 1]
    if not all(np.isfinite(risk).all() for risk in predictions.values()):
        raise RuntimeError("Nonfinite predicted probabilities")
    return pd.DataFrame(predictions, index=test.index)


def pooled_predictions():
    pooled = d.assign(event=(d.terminated & (d.duration <= HORIZON)).astype(int), weight=1.)
    pooled = pooled[(pooled.event == 1) | (pooled.duration > HORIZON)].copy()
    rng = np.random.default_rng(388)
    folds = {}
    for _, group in pooled.groupby("cohort"):
        patients = rng.permutation(group.patient.unique())
        folds.update(zip(patients, np.arange(len(patients)) % 5))
    pooled["fold"] = pooled.patient.map(folds)
    predictions = []
    for fold in range(5):
        train, test = pooled[pooled.fold != fold], pooled[pooled.fold == fold]
        assert not set(train.patient) & set(test.patient)
        predictions.append(predict(train, test, cohort_intercepts=True))
    return pooled, pd.concat(predictions).loc[pooled.index]


def summarize(label, test, predictions):
    outcomes, weights = test.event.to_numpy(), test.weight.to_numpy()
    scores = {name: evaluate(outcomes, risk.to_numpy(), weights)[:2]
              for name, risk in predictions.items()}
    assert np.isfinite(list(scores.values())).all()
    for name, (auc, brier) in scores.items():
        info = dict(holdout=label, model=name, episodes=len(test),
                    patients=test.patient.nunique(), auc=auc, brier=brier)
        yield info
        for baseline in COMPARISONS.get(name, ()):
            changes = paired_delta(test, predictions[baseline].to_numpy(),
                                   predictions[name].to_numpy())
            row = dict(info, baseline=baseline)
            for j, (metric, draws) in enumerate(zip(("auc", "brier"), changes)):
                assert np.isclose(draws[0], scores[name][j] - scores[baseline][j])
                valid = draws[1:][np.isfinite(draws[1:])]
                if len(valid) < 900:
                    raise RuntimeError(f"Too few valid bootstrap draws for {label}, {name}, {metric}")
                lo, hi = np.quantile(valid, [.025, .975])
                row.update({f"delta_{metric}": draws[0], f"{metric}_lo": lo,
                            f"{metric}_hi": hi, f"{metric}_valid_draws": len(valid)})
            yield row


def external_refits(cohort):
    """Resample patients in both training and testing and refit all models."""
    rng = np.random.default_rng(491)
    blocks = {name: list(frame.groupby("patient")) for name, frame in d.groupby("cohort")}
    training = [name for name in blocks if name != cohort]
    pairs = [(name, baseline) for name, parents in COMPARISONS.items() for baseline in parents]

    def sample(cohorts):
        return pd.concat([blocks[name][index][1] for name in cohorts
                          for index in rng.integers(len(blocks[name]), size=len(blocks[name]))],
                         ignore_index=True)

    def score(test, prediction):
        return {name: prediction_metrics(test.event.to_numpy(), risk.to_numpy(), test.weight.to_numpy())
                for name, risk in prediction.items()}

    train = weight_outcomes(d[d.cohort.ne(cohort)], HORIZON)
    test = weight_outcomes(d[d.cohort.eq(cohort)], HORIZON)
    assert not set(train.patient) & set(test.patient)
    predictions = predict(train, test, cohort_intercepts=False)
    point_rows = list(summarize(cohort, test, predictions))
    point_scores = score(test, predictions)
    episodes, patients = len(test), test.patient.nunique()
    changes = []
    for _ in range(500):
        train = weight_outcomes(sample(training), HORIZON)
        test = weight_outcomes(sample([cohort]), HORIZON)
        outcomes, weights = test.event.to_numpy(), test.weight.to_numpy()
        if not outcomes.any() or not ((outcomes == 0) & (weights > 0)).any():
            continue
        predictions = predict(train, test, cohort_intercepts=False)
        scores = score(test, predictions)
        changes.append([scores[name] - scores[baseline] for name, baseline in pairs])
    if len(changes) < 450:
        raise RuntimeError(f"Too few valid refits for {cohort}")
    low, high = np.quantile(changes, [.025, .975], axis=0)

    point = {(row["model"], row["baseline"]): row for row in point_rows if "baseline" in row}
    refits, extended = [], []
    for i, pair in enumerate(pairs):
        row = dict(point[pair])
        for j, metric in enumerate(("auc", "brier")):
            row.update({f"{metric}_lo": low[i, j], f"{metric}_hi": high[i, j],
                        f"{metric}_valid_draws": len(changes)})
        refits.append(row)
        model, baseline = pair
        for metric in metric_rows(point_scores[baseline], point_scores[model], np.asarray(changes)[:, i]):
            extended.append(dict(study="density_integration", cohort=cohort, model=model,
                                 baseline=baseline, episodes=episodes, patients=patients, **metric))
    print(f"Completed {cohort} refits", flush=True)
    return point_rows, refits, extended


def pooled_extended(test, predictions):
    y, weights = test.event.to_numpy(), test.weight.to_numpy()
    scores = {name: prediction_metrics(y, risk.to_numpy(), weights) for name, risk in predictions.items()}
    _, groups = np.unique(test.patient, return_inverse=True)
    blocks = [np.flatnonzero(groups == i) for i in range(groups.max() + 1)]
    rng = np.random.default_rng(921)
    samples = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
               for _ in range(1000)]
    boot = {}
    for name, risk in predictions.items():
        p = risk.to_numpy()
        boot[name] = np.asarray([prediction_metrics(y[ix], p[ix], weights[ix]) for ix in samples])
    for model, parents in COMPARISONS.items():
        for baseline in parents:
            for metric in metric_rows(scores[baseline], scores[model], boot[model] - boot[baseline]):
                yield dict(study="density_integration", cohort="Pooled patients", model=model,
                           baseline=baseline, episodes=len(test), patients=len(blocks), **metric)


if __name__ == "__main__":
    pooled, predictions = pooled_predictions()
    rows = list(summarize("Pooled patients", pooled, predictions))
    extended = list(pooled_extended(pooled, predictions))
    refits = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        for point_rows, cohort_refits, cohort_extended in executor.map(external_refits, sorted(d.cohort.unique())):
            rows.extend(point_rows)
            refits.extend(cohort_refits)
            extended.extend(cohort_extended)
    pd.DataFrame(rows).to_csv(tables / "density_integration_ablation.csv", index=False)
    pd.DataFrame(refits).to_csv(tables / "density_integration_external_refits.csv", index=False)
    pd.DataFrame(extended).to_csv(tables / "density_integration_extended_metrics.csv", index=False)
