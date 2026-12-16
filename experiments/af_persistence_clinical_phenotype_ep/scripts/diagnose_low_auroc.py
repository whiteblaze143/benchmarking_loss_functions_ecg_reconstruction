"""Fold-level diagnostic replay of the frozen 48-hour internal validation."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from replay_predictive_uncertainty import parent

REGIME = "Matched_48h_95pct_ChronoNonAF_PtGroupedCV"
ARMS = {
    "population": [],
    "A_Short6h_BurdenDensity": ["burden_full_6h", "w6h_zero", "density_unk_as_nonaf_6h"],
    "B_LongW_BurdenDensity": ["burden_full_48h", "density_unk_as_nonaf_48h"],
    "E_ConvPers_A5": parent.LOCKED_ARMS["A5_ConvHistory_Pers"],
}


def weighted_metrics(time, event, prediction, weights_multiplier=None):
    _, outcome, weight = parent.corrected_ipcw_B_numpy(time, event, parent.HORIZON)
    if weights_multiplier is not None:
        weight = weight * weights_multiplier
    auc, brier, _ = parent.fast_weighted_auroc_and_briers(outcome, weight, prediction)
    return outcome, weight, auc, brier


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    mask = ((data.unk_frac_6h <= 0.05) & (data.unk_frac_48h <= 0.05)
            & data.density_unk_as_nonaf_6h.notna() & data.density_unk_as_nonaf_48h.notna())
    data = data[mask].reset_index(drop=True)
    data["w6h_burden"] = data.burden_full_6h
    data["w6h_density_fill"] = data.density_unk_as_nonaf_6h
    data["delta_scale"] = data.density_unk_as_nonaf_6h - data.density_unk_as_nonaf_48h
    time = np.maximum(data.remaining_sec.to_numpy(float), 1e-3)
    event = data.terminated.to_numpy(int)
    target = (event == 1) & (time <= parent.HORIZON)
    splits = list(parent.StratifiedGroupKFold(n_splits=5).split(data, target, data.patient_id))
    frozen = pd.read_csv(parent.RES / "multiscale_prediction_benchmark.csv")
    frozen = frozen[frozen.regime == REGIME].set_index(["model", "arm"])
    folds, summary = [], []
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        for arm, columns in ARMS.items():
            if arm == "population" and model == "M17_LogisticHazard":
                continue
            probability = np.full(len(data), np.nan)
            fold_values, pair_weights = [], []
            for fold, (train_idx, test_idx) in enumerate(splits):
                train = data.iloc[train_idx].reset_index(drop=True)
                test = data.iloc[test_idx].reset_index(drop=True)
                assert set(train.patient_id).isdisjoint(test.patient_id)
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    state = parent.fit_model_state(model, train, columns, seed=2026, device="cpu",
                                                   horizon=parent.HORIZON)
                    pred, survival = parent.predict_model_state(state, test)
                np.testing.assert_allclose(pred, 1 - survival[:, -1], atol=1e-4, rtol=0)
                probability[test_idx] = pred
                y, w, auc, brier = weighted_metrics(time[test_idx], event[test_idx], pred)
                cases = (y == 1) & (w > 0)
                controls = (y == 0) & (w > 0)
                pair_weight = w[cases].sum() * w[controls].sum()
                fold_values.append(auc)
                pair_weights.append(pair_weight)
                calibration = parent.eval_cal(y, w, pred)
                train_target = target[train_idx]
                folds.append(dict(model=model, arm=arm, fold=fold + 1,
                                  train_patients=train.patient_id.nunique(),
                                  test_patients=test.patient_id.nunique(), train_episodes=len(train),
                                  test_episodes=len(test), train_events_60m=int(train_target.sum()),
                                  test_events_60m=int(cases.sum()), test_controls=int(controls.sum()),
                                  test_censored_before_60m=int((w == 0).sum()),
                                  prediction_min=pred.min(), prediction_max=pred.max(), prediction_mean=pred.mean(),
                                  auroc=auc, brier=brier, calibration_difference=calibration["cal_in_large"],
                                  calibration_slope=calibration["cal_slope"], warnings=len(captured),
                                  warning_categories="|".join(sorted({item.category.__name__ for item in captured}))))
            if not np.isfinite(probability).all():
                raise ValueError("Incomplete held-out predictions")
            _, _, pooled, pooled_brier = weighted_metrics(time, event, probability)
            if arm != "population":
                np.testing.assert_allclose(pooled, frozen.loc[(model, arm), "auroc_corrected"],
                                           rtol=0, atol=1e-12)
            patient_n = data.groupby("patient_id").patient_id.transform("size").to_numpy()
            _, _, balanced, _ = weighted_metrics(time, event, probability, 1 / patient_n)
            by_cohort = []
            for cohort in sorted(data.cohort.unique()):
                idx = (data.cohort == cohort).to_numpy()
                by_cohort.append(weighted_metrics(time[idx], event[idx], probability[idx])[2])
            fold_values = np.asarray(fold_values)
            pair_weights = np.asarray(pair_weights)
            valid = np.isfinite(fold_values) & (pair_weights > 0)
            summary.append(dict(model=model, arm=arm, episodes=len(data), patients=data.patient_id.nunique(),
                                pooled_auroc=pooled, pooled_brier=pooled_brier, patient_balanced_auroc=balanced,
                                fold_macro_auroc=np.mean(fold_values) if valid.all() else np.nan,
                                fold_pair_weighted_auroc=np.average(fold_values, weights=pair_weights)
                                if valid.all() else np.nan,
                                cohort_macro_auroc=np.mean(by_cohort) if np.isfinite(by_cohort).all() else np.nan,
                                valid_folds=valid.sum(), folds=len(splits)))
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(folds).to_csv(out / "low_auroc_fold_diagnostics.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "low_auroc_aggregation.csv", index=False)


if __name__ == "__main__":
    main()
