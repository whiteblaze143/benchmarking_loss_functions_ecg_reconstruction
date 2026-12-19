"""Patient-pair discrimination with a common training model for each pair."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_low_auroc import ARMS, REGIME
from replay_predictive_uncertainty import parent


def cross_patient_auc(outcome, weights, prediction, patient):
    cases = np.flatnonzero((outcome == 1) & (weights > 0))
    controls = np.flatnonzero((outcome == 0) & (weights > 0))
    if not len(cases) or not len(controls):
        return np.nan, 0.0, 0
    eligible = patient[cases, None] != patient[controls][None, :]
    pair_weights = weights[cases, None] * weights[controls][None, :] * eligible
    comparison = prediction[cases, None] - prediction[controls][None, :]
    concordance = (comparison > 0).astype(float) + 0.5 * (comparison == 0)
    denominator = pair_weights.sum()
    if denominator == 0:
        return np.nan, 0.0, 0
    return float((concordance * pair_weights).sum() / denominator), float(denominator), int(eligible.sum())


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    mask = ((data.unk_frac_6h <= 0.05) & (data.unk_frac_48h <= 0.05)
            & data.density_unk_as_nonaf_6h.notna() & data.density_unk_as_nonaf_48h.notna())
    data = data[mask].reset_index(drop=True)
    data["w6h_burden"] = data.burden_full_6h
    data["w6h_density_fill"] = data.density_unk_as_nonaf_6h
    time = np.maximum(data.remaining_sec.to_numpy(float), 1e-3)
    event = data.terminated.to_numpy(int)
    patient = data.patient_id.to_numpy()
    # Common pooled censoring estimate is independent of predictions and training.
    _, outcome, weight = parent.corrected_ipcw_B_numpy(time, event, parent.HORIZON)
    pairs = []
    for first, second in combinations(np.unique(patient), 2):
        test_mask = np.isin(patient, [first, second])
        test_idx = np.flatnonzero(test_mask)
        placeholder = np.zeros(len(test_idx))
        _, pair_weight, comparisons = cross_patient_auc(
            outcome[test_idx], weight[test_idx], placeholder, patient[test_idx])
        if pair_weight <= 0:
            continue
        pairs.append((test_idx, pair_weight, comparisons))
    results = []
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        for arm in ("A_Short6h_BurdenDensity", "B_LongW_BurdenDensity"):
            values, weights, pair_counts = [], [], []
            for test_idx, pair_weight, comparisons in pairs:
                train_mask = ~np.isin(patient, patient[test_idx])
                train = data.loc[train_mask].reset_index(drop=True)
                test = data.iloc[test_idx].reset_index(drop=True)
                assert set(train.patient_id).isdisjoint(test.patient_id)
                state = parent.fit_model_state(model, train, ARMS[arm], seed=2026, device="cpu",
                                               horizon=parent.HORIZON)
                prediction, _ = parent.predict_model_state(state, test)
                auc, actual_weight, actual_pairs = cross_patient_auc(
                    outcome[test_idx], weight[test_idx], prediction, patient[test_idx])
                np.testing.assert_allclose(actual_weight, pair_weight)
                assert actual_pairs == comparisons and np.isfinite(auc)
                values.append(auc)
                weights.append(pair_weight)
                pair_counts.append(comparisons)
            results.append(dict(regime=REGIME, model=model, arm=arm, patients=data.patient_id.nunique(),
                                episodes=len(data), eligible_patient_pairs=len(pairs),
                                cross_patient_case_control_pairs=sum(pair_counts),
                                patient_pair_macro_auroc=np.mean(values),
                                ipcw_pair_weighted_auroc=np.average(values, weights=weights)))
            print(f"Completed {model} {arm} for {len(pairs)} patient pairs", flush=True)
    pd.DataFrame(results).to_csv(
        Path(__file__).resolve().parents[1] / "results/leave_patient_pair_out.csv", index=False)


if __name__ == "__main__":
    main()
