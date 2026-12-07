"""Matched pre-onset lookbacks and six-hour density coverage at one hour."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from external_validation import tables, weight_outcomes
from ambulatory_prediction_metrics import metric_rows, prediction_metrics

HORIZON = 3600
DRAWS = 500
KEY = ["cohort", "record", "patient", "run"]
FEATURES = ["burden", "log_runs", "log_recency", "density"]
OUTCOME = ["duration", "terminated"]


def prepare():
    source = pd.read_parquet(tables / "onset.parquet")
    source["log_runs"] = np.log1p(source.runs)
    source["log_recency"] = np.log1p(source.recency_sec)
    defined = source[source.status.eq("defined")].set_index(KEY + ["hours"], verify_integrity=True)
    short = defined.xs(1, level="hours")[FEATURES].add_suffix("_1h")
    medium = defined.xs(3, level="hours")[FEATURES].add_suffix("_3h")
    long = defined.xs(6, level="hours")
    matched = long[OUTCOME].join(long[FEATURES].add_suffix("_6h"))
    matched = matched.join(short, how="inner").join(medium, how="inner").reset_index()
    coverage = source[source.hours.eq(6) & source.status.isin(["defined", "zero_af_burden"])].copy()
    no_prior = coverage.status.eq("zero_af_burden")
    coverage["no_prior_af"] = no_prior.astype(int)
    coverage["log_recency"] = coverage.log_recency.mask(no_prior, 0)
    coverage["density_if_defined"] = (coverage.density - 1).mask(no_prior, 0)
    assert len(matched) == 2918 and len(coverage) == 3299 and no_prior.sum() == 244
    return matched, coverage


def score_models(train, test, specs, *, calibration=False, extended=False, horizon=HORIZON):
    train = weight_outcomes(train, horizon)
    test = weight_outcomes(test, horizon)
    y, weights = test.event.to_numpy(), test.weight.to_numpy()
    if len(np.unique(y[weights > 0])) != 2:
        return None
    scores = {}
    for model, columns in specs.items():
        x = sm.add_constant(train[columns].to_numpy(), has_constant="add")
        z = sm.add_constant(test[columns].to_numpy(), has_constant="add")
        assert np.isfinite(x).all() and np.isfinite(z).all()
        if calibration and np.linalg.matrix_rank(x[train.weight.to_numpy() > 0]) < x.shape[1]:
            return None
        fit = sm.GLM(train.event.to_numpy(), x, family=sm.families.Binomial(),
                     freq_weights=train.weight.to_numpy()).fit(maxiter=50)
        if not fit.converged:
            return None
        risk = fit.predict(z)
        metrics = [roc_auc_score(y, risk, sample_weight=weights),
                   np.mean(weights * (risk - y) ** 2)]
        if calibration:
            metrics.extend([np.average(y, weights=weights), np.average(risk, weights=weights)])
        if extended:
            metrics.extend(prediction_metrics(y, risk, weights)[2:])
        scores[model] = np.asarray(metrics)
    return scores


def compare(frame, study, specs, contrasts, *, calibration=False, extended_rows=None, held_out=None, horizon=HORIZON):
    blocks = {cohort: [group for _, group in subset.groupby("patient")]
              for cohort, subset in frame.groupby("cohort")}
    for cohort, test in frame.groupby("cohort"):
        if held_out is not None and cohort not in held_out:
            continue
        train = frame[frame.cohort.ne(cohort)]
        assert not set(train.patient) & set(test.patient)
        point = score_models(train, test, specs, calibration=calibration, extended=extended_rows is not None, horizon=horizon)
        rng = np.random.default_rng(491)
        training = [key for key in blocks if key != cohort]

        def sample(cohorts):
            return pd.concat([blocks[key][i] for key in cohorts
                              for i in rng.integers(len(blocks[key]), size=len(blocks[key]))],
                             ignore_index=True)

        draws = []
        for _ in range(DRAWS):
            scores = score_models(sample(training), sample([cohort]), specs, calibration=calibration, extended=extended_rows is not None, horizon=horizon)
            if scores is not None:
                draws.append([scores[model] - scores[base] for base, model in contrasts])
        if point is None or len(draws) < 0.9 * DRAWS:
            raise RuntimeError(f"Insufficient valid models for {study}, {cohort}")
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        for i, (base, model) in enumerate(contrasts):
            row = dict(study=study, cohort=cohort, episodes=len(test),
                       patients=test.patient.nunique(), baseline=base, model=model, draws=len(draws))
            for j, metric in enumerate(("auc", "brier")):
                row.update({f"base_{metric}": point[base][j], f"model_{metric}": point[model][j],
                            f"delta_{metric}": point[model][j] - point[base][j],
                            f"{metric}_lo": lo[i, j], f"{metric}_hi": hi[i, j]})
            if calibration:
                observed = point[model][2]
                row.update(observed_risk=observed, base_predicted_risk=point[base][3],
                           model_predicted_risk=point[model][3],
                           base_calibration_error=point[base][3] - observed,
                           model_calibration_error=point[model][3] - observed)
            if extended_rows is not None:
                indices = [0, 1, *range(4 if calibration else 2, len(point[model]))]
                for metric in metric_rows(point[base][indices], point[model][indices],
                                          np.asarray(draws)[:, i, :][:, indices]):
                    extended_rows.append(dict(study=study, cohort=cohort, baseline=base, model=model,
                                              episodes=len(test), patients=test.patient.nunique(), **metric))
            yield row
        print(f"Completed {study} for {cohort}", flush=True)


if __name__ == "__main__":
    matched, coverage = prepare()
    lookback = {}
    for hours in (1, 3, 6):
        columns = [f"{column}_{hours}h" for column in FEATURES]
        lookback[f"history_{hours}h"] = columns[:-1]
        lookback[f"density_{hours}h"] = columns
    contrasts = [(f"history_{h}h", f"density_{h}h") for h in (1, 3, 6)]
    contrasts += [(f"{form}_6h", f"{form}_{h}h") for form in ("history", "density") for h in (1, 3)]
    specs = {"history": FEATURES[:3] + ["no_prior_af"],
             "density": FEATURES[:3] + ["no_prior_af", "density_if_defined"]}
    extended = []
    rows = list(compare(matched, "matched_lookback", lookback, contrasts, extended_rows=extended))
    rows.extend(compare(coverage, "expanded_coverage", specs, [("history", "density")], extended_rows=extended))
    pd.DataFrame(rows).to_csv(tables / "ambulatory_history_ablation.csv", index=False)
    pd.DataFrame(extended).to_csv(tables / "ambulatory_history_extended_metrics.csv", index=False)
