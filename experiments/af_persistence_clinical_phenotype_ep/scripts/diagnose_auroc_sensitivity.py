"""Fixed-fold regularization and patient-influence sensitivity for low AUROC."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from diagnose_low_auroc import ARMS, REGIME, weighted_metrics
from replay_predictive_uncertainty import parent

from common_survival import build_person_period


def fit_with_regularization(train, columns, strength):
    state = parent.fit_model_state("M03_RegDiscreteLogit", train, columns, seed=2026,
                                   device="cpu", horizon=parent.HORIZON)
    if strength == 10:
        return state
    matrix = state["sc"].transform(state["imp"].transform(train[columns].to_numpy(float)))
    time = train.remaining_sec.clip(lower=1e-3).to_numpy(float)
    event = train.terminated.to_numpy(int)
    xp, tp, yp, _ = build_person_period(time, event, matrix, state["bins"])
    design = np.column_stack([xp, tp, tp**2])
    model = LogisticRegression(C=strength, penalty="l2", solver="lbfgs", max_iter=500, random_state=2026)
    model.fit(design, yp)
    state["model"] = model
    return state


def evaluate(data, arm, strength):
    prediction = np.full(len(data), np.nan)
    fold_scores = []
    train_events = []
    for fold in sorted(data.fold.unique()):
        test_mask = data.fold.eq(fold).to_numpy()
        test = data.loc[test_mask].reset_index(drop=True)
        train = data.loc[~test_mask].reset_index(drop=True)
        assert set(train.patient_id).isdisjoint(test.patient_id)
        state = fit_with_regularization(train, ARMS[arm], strength)
        predicted, _ = parent.predict_model_state(state, test)
        prediction[test_mask] = predicted
        time = np.maximum(test.remaining_sec.to_numpy(float), 1e-3)
        event = test.terminated.to_numpy(int)
        fold_scores.append(weighted_metrics(time, event, predicted)[2])
        train_events.append(int(((train.terminated == 1) & (train.remaining_sec <= parent.HORIZON)).sum()))
    if not np.isfinite(prediction).all():
        raise ValueError("Incomplete predictions")
    time = np.maximum(data.remaining_sec.to_numpy(float), 1e-3)
    event = data.terminated.to_numpy(int)
    _, _, auc, brier = weighted_metrics(time, event, prediction)
    counts = data.groupby("patient_id").patient_id.transform("size").to_numpy()
    _, _, balanced, _ = weighted_metrics(time, event, prediction, 1 / counts)
    finite = np.isfinite(fold_scores)
    return dict(pooled_auroc=auc, brier=brier, patient_balanced_auroc=balanced,
                fold_macro_auroc=float(np.mean(fold_scores)) if finite.all() else np.nan,
                valid_folds=int(finite.sum()), n_folds=len(finite),
                min_train_60m_events=min(train_events), max_train_60m_events=max(train_events))


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    mask = ((data.unk_frac_6h <= 0.05) & (data.unk_frac_48h <= 0.05)
            & data.density_unk_as_nonaf_6h.notna() & data.density_unk_as_nonaf_48h.notna())
    data = data[mask].reset_index(drop=True)
    target = data.terminated.eq(1) & data.remaining_sec.le(parent.HORIZON)
    data["fold"] = -1
    for fold, (_, test) in enumerate(parent.StratifiedGroupKFold(n_splits=5).split(data, target, data.patient_id)):
        data.loc[test, "fold"] = fold
    if (data.groupby("patient_id").fold.nunique() != 1).any():
        raise ValueError("Patient assigned to more than one test fold")
    rank = data.groupby("patient_id", sort=False).size().sort_values(ascending=False, kind="stable")
    rows = []
    for drop in (0, 1, 2, 3):
        sample = data[~data.patient_id.isin(rank.index[:drop])].reset_index(drop=True)
        for strength in (0.01, 0.1, 1.0, 10.0, 100.0):
            for arm in ("A_Short6h_BurdenDensity", "B_LongW_BurdenDensity"):
                rows.append(dict(regime=REGIME, model="M03_RegDiscreteLogit", arm=arm,
                                 dropped_top_patients=drop, inverse_regularization_C=strength,
                                 patients=sample.patient_id.nunique(), episodes=len(sample),
                                 **evaluate(sample, arm, strength)))
    pd.DataFrame(rows).to_csv(
        Path(__file__).resolve().parents[1] / "results/low_auroc_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
