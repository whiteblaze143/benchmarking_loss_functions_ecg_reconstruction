"""Check training preprocessing and held-out outcome independence for M03 and M17."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("survival_checked", args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(1)
    data = pd.read_parquet(args.manifest).copy()
    data["patient_id"] = data.patient
    columns = module.LOCKED_ARMS["A5_ConvHistory_Pers"]
    rows = []
    for cohort in sorted(data.cohort.unique()):
        train = data[data.cohort != cohort].reset_index(drop=True)
        test = data[data.cohort == cohort].reset_index(drop=True)
        assert not (set(train.patient_id) & set(test.patient_id))
        for model in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            state = module.fit_model_state(model, train, columns, seed=2026, device="cpu")
            train_eb, _, expected_eb = module.add_eb_prior_column(train)
            independent_imputer = SimpleImputer(strategy="median").fit(train_eb[columns].to_numpy(float))
            expected_mean = independent_imputer.transform(train_eb[columns].to_numpy(float)).mean(axis=0)
            median_diff = float(np.max(np.abs(state["imp"].statistics_-independent_imputer.statistics_)))
            mean_diff = float(np.max(np.abs(state["sc"].mean_-expected_mean)))
            pred, surv = module.predict_model_state(state, test)
            altered = test.copy()
            altered["remaining_sec"] = 1e9
            altered["terminated"] = ~altered.terminated.astype(bool)
            modified_pred, modified_surv = module.predict_model_state(state, altered)
            outcome_diff = float(np.max(np.abs(pred-modified_pred)))
            survival_diff = float(np.max(np.abs(surv-modified_surv)))
            monotonic_violations = int((np.diff(surv, axis=1) > 1e-8).sum())
            assert np.allclose(state["eb_params"], expected_eb) and median_diff < 1e-12 and mean_diff < 1e-12
            assert outcome_diff < 1e-12 and survival_diff < 1e-12 and monotonic_violations == 0
            rows.append({"heldout_cohort": cohort, "model": model, "train_episodes": len(train), "test_episodes": len(test),
                         "train_patients": train.patient_id.nunique(), "test_patients": test.patient_id.nunique(),
                         "patient_overlap": 0, "imputer_max_abs_difference": median_diff, "scaler_max_abs_difference": mean_diff,
                         "outcome_perturbation_max_difference": outcome_diff, "survival_monotonicity_violations": monotonic_violations})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
