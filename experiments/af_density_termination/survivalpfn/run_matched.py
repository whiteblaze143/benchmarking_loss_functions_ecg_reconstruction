"""Matched ambulatory survival predictions using the published SurvivalPFN package."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, LogNormalAFTFitter, WeibullAFTFitter
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from survivalpfn import SurvivalEstimator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ambulatory_prior_episode_ablation import prepare, verify_original
from external_validation import paired_delta, tables, weight_outcomes

HORIZONS = np.array([360, 900, 1800, 3600, 7200, 21600], dtype=np.float32)
HISTORY = ["burden", "log_runs", "log_recency"]
PRIOR = "log_last_duration"
LONGEST = "longest_share"
SPECS = {
    "density": ["density"], "burden": ["burden"], "count": ["log_runs"],
    "recency": ["log_recency"], "previous": [PRIOR],
    "burden_density": ["burden", "density"],
    "history": HISTORY, "history_density": HISTORY + ["density"],
    "longest": HISTORY + [LONGEST], "longest_density": HISTORY + [LONGEST, "density"],
    "previous_history": HISTORY + [PRIOR],
    "previous_history_density": HISTORY + [PRIOR, "density"],
    "full": HISTORY + [PRIOR, LONGEST],
    "full_density": HISTORY + [PRIOR, LONGEST, "density"],
}
KEY = ["cohort", "patient", "record", "run"]
OUTCOME = ["duration", "terminated"]


def smoke(estimator):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(72, 3)).astype(np.float32)
    time = rng.uniform(60, 36000, len(x)).astype(np.float32)
    event = (rng.uniform(size=len(x)) > 0.25).astype(np.float32)
    estimator.fit(X=x[:64], T=time[:64], delta=event[:64])
    survival = estimator.S(x[64:], HORIZONS)
    check_curve(survival, 8)
    np.testing.assert_allclose(survival, estimator.S(x[64:][::-1].copy(), HORIZONS)[::-1],
                               atol=1e-5, rtol=1e-5)
    print("Synthetic SurvivalPFN inference passed", flush=True)


def check_curve(survival, rows):
    assert survival.shape == (rows, len(HORIZONS))
    assert np.isfinite(survival).all()
    assert ((survival >= -1e-6) & (survival <= 1 + 1e-6)).all()
    assert (np.diff(survival, axis=1) <= 1e-6).all()


def splits(frame, seed=388):
    rng = np.random.default_rng(seed)
    legacy = frame[(frame.terminated & frame.duration.le(3600)) | frame.duration.gt(3600)]
    folds = {}
    for _, group in legacy.groupby("cohort"):
        patients = rng.permutation(group.patient.unique())
        folds.update(zip(patients, np.arange(len(patients)) % 5))
    assert set(folds) == set(frame.patient)
    assignment = frame.patient.map(folds)
    for fold in range(5):
        yield "legacy_grouped", str(fold), assignment.eq(fold)
    for cohort in frame.cohort.unique():
        yield "cohort_holdout", cohort, frame.cohort.eq(cohort)


def fit_predict(model, estimator, train, test, columns):
    if model == "SurvivalPFN":
        estimator.fit(X=train[columns].to_numpy(dtype=np.float32),
                      T=train.duration.to_numpy(dtype=np.float32),
                      delta=train.terminated.to_numpy(dtype=np.float32))
        return np.asarray(estimator.S(test[columns].to_numpy(dtype=np.float32), HORIZONS))
    if model == "KaplanMeier":
        fit = KaplanMeierFitter().fit(train.duration, train.terminated)
        return np.broadcast_to(fit.predict(HORIZONS).to_numpy(), (len(test), len(HORIZONS)))
    fit = {
        "Cox": CoxPHFitter,
        "WeibullAFT": WeibullAFTFitter,
        "LogNormalAFT": LogNormalAFTFitter,
    }[model]().fit(train[columns + OUTCOME], duration_col="duration", event_col="terminated")
    return fit.predict_survival_function(test[columns], times=HORIZONS).to_numpy().T


CLASSIFIERS = {
    "Logistic": lambda: LogisticRegression(C=np.inf, max_iter=1000),
    "RidgeLogistic": lambda: LogisticRegression(C=1, max_iter=1000),
    "RandomForestClassifier": lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=10, random_state=388, n_jobs=4),
}


def classify(model, train, test, columns):
    risks = []
    for horizon in HORIZONS.astype(int):
        scored = weight_outcomes(train, horizon).query("weight > 0")
        fitted = CLASSIFIERS[model]().fit(scored[columns], scored.event,
                                          sample_weight=scored.weight)
        risks.append(fitted.predict_proba(test[columns])[:, 1])
    return np.column_stack(risks)


def evaluate(predictions, patient_balanced=False):
    rows = []
    for (protocol, model, spec, population), group in predictions.groupby(
            ["protocol", "model", "spec", "population"]):
        for cohort, subset in [("Pooled", group), *group.groupby("cohort")]:
            for horizon in HORIZONS.astype(int):
                scored = weight_outcomes(subset, horizon)
                y, weights = scored.event, scored.weight
                risk = scored[f"risk_{horizon}"]
                denominator = len(scored)
                if patient_balanced:
                    weights = weights / scored.groupby("patient").patient.transform("size")
                    denominator = scored.patient.nunique()
                supported = y[weights.gt(0)].nunique() == 2
                rows.append(dict(protocol=protocol, model=model, spec=spec, population=population,
                                 cohort=cohort, horizon=horizon, episodes=len(scored),
                                 patients=scored.patient.nunique(),
                                 auc=roc_auc_score(y, risk, sample_weight=weights) if supported else np.nan,
                                 brier=np.sum(weights * (y - risk) ** 2) / denominator if supported else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", action="store_true")
    parser.add_argument("--grouped-seed", type=int, default=388)
    parser.add_argument("--context-size", type=int, choices=[512, 1024, 2048])
    parser.add_argument("--patient-balanced-context", action="store_true")
    sensitivity = parser.add_mutually_exclusive_group()
    sensitivity.add_argument("--landmark", type=int, choices=[360, 1800])
    sensitivity.add_argument("--multi-run", action="store_true")
    sensitivity.add_argument("--one-episode-per-patient", action="store_true")
    sensitivity.add_argument("--exclude-high-contributors", action="store_true")
    sensitivity.add_argument("--source-annotation", action="store_true")
    sensitivity.add_argument("--matched-history-hours", type=int, choices=[3, 12])
    parser.add_argument("--reference-history", action="store_true",
                        help="Keep six-hour features on the matched alternate-window population.")
    args = parser.parse_args()
    if (args.matched_history_hours or args.source_annotation) and not args.core:
        parser.error("Alternate history and annotation analyses require --core")
    if args.reference_history and not args.matched_history_hours:
        parser.error("--reference-history requires --matched-history-hours")
    args.out.mkdir(parents=True, exist_ok=True)
    estimator = SurvivalEstimator(device=args.device, model_path=args.checkpoint, calibrate=False)
    smoke(estimator)
    frame = prepare()
    verify_original(frame)
    assert int(frame.terminated.sum()) == 3029
    print(frame.groupby("cohort").agg(episodes=("run", "size"), patients=("patient", "nunique")),
          flush=True)
    pd.DataFrame([
        {"spec": name, "predictors": ",".join(columns),
         "requires_complete_previous": PRIOR in columns}
        for name, columns in {"null": [], **SPECS}.items()
    ]).to_csv(args.out / "feature_ablation_registry.csv", index=False)
    results = []
    split_rows = []
    context_rows = []
    original_splits = list(splits(frame, args.grouped_seed))
    if args.grouped_seed != 388:
        original_splits = [split for split in original_splits if split[0] == "legacy_grouped"]
    if args.source_annotation:
        from source_episode_ids import source_episodes

        source = source_episodes(tables)
        source = source[source.status.eq("defined") & source.patient.isin(frame.patient)].copy()
        source["log_runs"] = np.log1p(source.runs)
        source["log_recency"] = np.log1p(source.recency_sec)
        source["prior_available"] = pd.NA
        assert not source.duplicated(KEY).any()
        original_splits = [
            (protocol, split, source.patient.isin(frame.loc[mask, "patient"]))
            for protocol, split, mask in original_splits
        ]
        frame = source
    if args.landmark:
        frame = frame[frame.duration.gt(args.landmark)].copy()
        frame["duration"] -= args.landmark
    if args.multi_run:
        frame = frame[frame.runs.ge(2)]
    if args.one_episode_per_patient:
        frame = frame.sort_values(["record", "end", "run"]).drop_duplicates("patient")
    if args.exclude_high_contributors:
        high = frame.groupby("patient").size().sort_values(ascending=False).head(9).index
        frame = frame[~frame.patient.isin(high)]
    if args.matched_history_hours:
        features = ["burden", "density", "runs", "recency_sec", "longest_share"]
        alternate = pd.read_parquet(tables / "onset.parquet").query(
            "hours == @args.matched_history_hours and status == 'defined'"
        ).set_index(KEY, verify_integrity=True)
        matched = alternate.reindex(pd.MultiIndex.from_frame(frame[KEY]))
        available = matched[features + OUTCOME].notna().all(axis=1).to_numpy()
        frame = frame.loc[available].copy()
        matched = matched.loc[available]
        for field in OUTCOME:
            np.testing.assert_array_equal(frame[field].to_numpy(), matched[field].to_numpy())
        if not args.reference_history:
            frame[features] = matched[features].to_numpy()
            frame["log_runs"] = np.log1p(frame.runs)
            frame["log_recency"] = np.log1p(frame.recency_sec)
    frame[KEY + OUTCOME + ["end", "prior_available"]].to_parquet(
        args.out / "episode_manifest.parquet", index=False)
    for protocol, split, original_mask in original_splits:
        is_test = original_mask.loc[frame.index]
        assert set(frame.loc[is_test, "patient"]).isdisjoint(frame.loc[~is_test, "patient"])
        split_rows.append(frame.loc[is_test, ["cohort", "patient"]].drop_duplicates().assign(
            protocol=protocol, split=split))
        for population in ("all", "complete_previous"):
            if args.core and population != "all":
                continue
            eligible = frame if population == "all" else frame[frame.prior_available.eq(1)]
            train, test = eligible[~is_test.loc[eligible.index]], eligible[is_test.loc[eligible.index]]
            specs = {name: cols for name, cols in SPECS.items()
                     if population == "complete_previous" or PRIOR not in cols}
            if args.core:
                specs = {name: specs[name] for name in ("history", "history_density")}
            contexts = [train]
            if args.context_size and args.context_size < len(train):
                weights = None
                if args.patient_balanced_context:
                    weights = 1 / train.groupby("patient").patient.transform("size")
                contexts = [train.sample(n=args.context_size, weights=weights, random_state=seed)
                            for seed in range(388, 393)]
            context_rows.extend(
                context[KEY].assign(protocol=protocol, split=split, population=population, draw=draw,
                                    row=np.arange(len(context)))
                for draw, context in enumerate(contexts)
            )
            models = ["KaplanMeier", "Cox", "SurvivalPFN", "WeibullAFT", "LogNormalAFT"]
            if args.context_size:
                models.append("CoxMatchedContext")
            if not args.core:
                models.extend(CLASSIFIERS)
            for model in models:
                if args.core and model.endswith("AFT"):
                    continue
                model_specs = {"null": []} if model == "KaplanMeier" else specs
                for spec, columns in model_specs.items():
                    if model in CLASSIFIERS:
                        risk = classify(model, train, test, columns)
                    elif model in ("SurvivalPFN", "CoxMatchedContext"):
                        family = "Cox" if model == "CoxMatchedContext" else model
                        survival = np.mean([fit_predict(family, estimator, context, test, columns)
                                            for context in contexts], axis=0)
                    else:
                        survival = fit_predict(model, estimator, train, test, columns)
                    if model not in CLASSIFIERS:
                        check_curve(survival, len(test))
                        risk = 1 - survival
                    output = test[KEY + OUTCOME].assign(protocol=protocol, split=split,
                                                        model=model, spec=spec, population=population)
                    output[[f"risk_{t}" for t in HORIZONS.astype(int)]] = risk
                    results.append(output)
                    print(protocol, split, population, model, spec, len(train), len(test), flush=True)
    predictions = pd.concat(results, ignore_index=True)
    predictions.to_parquet(args.out / "held_out_predictions.parquet", index=False)
    pd.concat(context_rows, ignore_index=True).to_parquet(args.out / "context_manifest.parquet", index=False)
    pd.concat(split_rows, ignore_index=True).to_csv(args.out / "patient_splits.csv", index=False)
    predictions[["model", "spec", "population"]].drop_duplicates().to_csv(
        args.out / "prediction_model_registry.csv", index=False)
    scores = evaluate(predictions)
    is_classifier = scores.model.isin(CLASSIFIERS)
    scores[~is_classifier].to_csv(args.out / "benchmark_survival.csv", index=False)
    scores[is_classifier].to_csv(args.out / "benchmark_classification.csv", index=False)
    keys = ["protocol", "model", "population", "cohort", "horizon"]
    evaluate(predictions, patient_balanced=True).to_csv(
        args.out / "patient_balanced_results.csv", index=False)
    scores[scores.protocol.eq("cohort_holdout")].to_csv(
        args.out / "leave_one_cohort_out_results.csv", index=False)
    pairs = [
        ("burden", "burden_density"), ("history", "history_density"),
        ("longest", "longest_density"), ("previous_history", "previous_history_density"),
        ("full", "full_density"), ("history", "previous_history"), ("longest", "full"),
    ]
    contrasts = pd.concat([
        scores[scores.spec.eq(base)].merge(
            scores[scores.spec.eq(augmented)], on=keys, suffixes=("_base", "_augmented"),
            validate="one_to_one")
        for base, augmented in pairs
    ], ignore_index=True)
    contrasts["delta_auc"] = contrasts.auc_augmented - contrasts.auc_base
    contrasts["brier_improvement"] = contrasts.brier_base - contrasts.brier_augmented
    adds_density = contrasts.spec_augmented.str.endswith("density")
    contrasts[adds_density].to_csv(args.out / "density_incremental_value.csv", index=False)
    contrasts[~adds_density].to_csv(args.out / "previous_duration_incremental_value.csv", index=False)
    paired = []
    primary = predictions[predictions.spec.isin(["history", "history_density"])]
    for (protocol, model, population, cohort), group in primary.groupby(
            ["protocol", "model", "population", "cohort"]):
        wide = group.pivot(index=KEY + OUTCOME, columns="spec", values="risk_3600").reset_index()
        assert wide[["history", "history_density"]].notna().all().all()
        scored = weight_outcomes(wide, 3600)
        auc, brier = paired_delta(scored, scored.history.to_numpy(),
                                  scored.history_density.to_numpy())
        if np.isfinite(auc).any():
            auc_low, auc_high = np.nanquantile(auc[1:], [0.025, 0.975])
        else:
            auc_low = auc_high = np.nan
        brier_low, brier_high = np.quantile(-brier[1:], [0.025, 0.975])
        paired.append(dict(protocol=protocol, model=model, population=population, cohort=cohort,
                           episodes=len(scored), patients=scored.patient.nunique(),
                           delta_auc=auc[0], auc_low=auc_low, auc_high=auc_high,
                           brier_improvement=-brier[0], brier_low=brier_low, brier_high=brier_high,
                           valid_auc_draws=np.isfinite(auc[1:]).sum(),
                           uncertainty="fixed predictions and censoring weights"))
    pd.DataFrame(paired).to_csv(args.out / "paired_bootstrap_results.csv", index=False)



if __name__ == "__main__":
    main()
