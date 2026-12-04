"""One-hour model reporting evidence from the frozen eligible episode ledger."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from external_validation import d, evaluate, tables, weight_outcomes

HORIZON = 3600
DRAWS = 1000
TERMS = ["burden", "log_runs", "log_recency", "density"]
rng = np.random.default_rng(491)
blocks = {c: [x for _, x in g.groupby("patient")] for c, g in d.groupby("cohort")}


def sample(cohorts):
    return pd.concat([blocks[c][i] for c in cohorts
                      for i in rng.integers(len(blocks[c]), size=len(blocks[c]))],
                     ignore_index=True)


def compare(train, test):
    train, test = (weight_outcomes(x, HORIZON) for x in (train, test))
    metrics, fits = [], []
    for terms in (TERMS[:-1], TERMS):
        x = sm.add_constant(train[terms], has_constant="add")
        z = sm.add_constant(test[terms], has_constant="add")
        fit = sm.GLM(train.event, x, family=sm.families.Binomial(),
                     freq_weights=train.weight).fit(maxiter=50)
        if not fit.converged:
            raise ValueError("nonconvergent logistic fit")
        metrics.append(evaluate(test.event.to_numpy(), fit.predict(z).to_numpy(),
                                test.weight.to_numpy()))
        fits.append(fit.params)
    return np.array(metrics), fits


def main():
    characteristics, performance, coefficients = [], [], []
    for held in blocks:
        other = [c for c in blocks if c != held]
        train, test = d[d.cohort.isin(other)], d[d.cohort.eq(held)]
        for role, data in (("development", train), ("evaluation", test)):
            data = weight_outcomes(data, HORIZON)
            for cov in ("density", "burden", "runs", "recency_sec", "longest_share", "duration"):
                lo, median, hi = data[cov].quantile([.25, .5, .75])
                characteristics.append(dict(held_out=held, role=role, patients=data.patient.nunique(),
                    episodes=len(data), events=int(data.event.sum()), controls=int(((data.event == 0) &
                    (data.weight > 0)).sum()), early_censored=int((data.weight == 0).sum()),
                    variable=cov, missing=int(data[cov].isna().sum()), q25=lo, median=median, q75=hi))
        point, fits = compare(train, test)
        draws = []
        for _ in range(DRAWS):
            training, testing = sample(other), sample([held])
            try:
                draws.append(compare(training, testing)[0])
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
                draws.append(np.full((2, 4), np.nan))
        draws = np.array(draws)
        for k, model in enumerate(("history", "history_density")):
            for term, value in fits[k].items():
                coefficients.append(dict(held_out=held, model=model, term=term, coefficient=value))
            for j, metric in enumerate(("auc", "brier", "observed_risk", "mean_predicted_risk")):
                values = draws[:, k, j]
                values = values[np.isfinite(values)]
                bounds = np.quantile(values, [.025, .975]) if len(values) >= 900 else [np.nan, np.nan]
                performance.append(dict(held_out=held, model=model, metric=metric,
                    estimate=point[k, j], ci_low=bounds[0], ci_high=bounds[1], valid_draws=len(values)))
        print(f"{held}: completed {DRAWS} resampling attempts", flush=True)
    for name, rows in (("reporting_dev_test_characteristics", characteristics),
                       ("reporting_absolute_performance", performance),
                       ("reporting_holdout_coefficients", coefficients)):
        pd.DataFrame(rows).to_csv(tables / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
