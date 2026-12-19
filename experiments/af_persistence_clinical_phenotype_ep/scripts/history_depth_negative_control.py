"""Depth-matched prior-outcome shuffle applied separately within each validation split."""
from pathlib import Path

import numpy as np
import pandas as pd

from history_depth_comparison import ARMS, baseline, enrich, parent, score

MODES = ("LOCO", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL")


def shuffle_outcomes(data, rng):
    """Shuffle termination counts within cohort and resolved-outcome count."""
    out = data.copy().reset_index(drop=True)
    field = "f4_n_prior_term_60m"
    for indices in out.groupby(["cohort", "f4_n_prior_resolved_60m"], sort=True).indices.values():
        out.loc[indices, field] = rng.permutation(out.loc[indices, field].to_numpy())
    out["f4_n_prior_nonterm_60m"] = out.f4_n_prior_resolved_60m - out[field]
    return out


def split_indices(data, mode):
    if mode == "LOCO":
        return [(np.flatnonzero(data.cohort != cohort), np.flatnonzero(data.cohort == cohort))
                for cohort in sorted(data.cohort.unique())]
    event = (data.terminated == 1) & (data.remaining_sec <= parent.HORIZON)
    return list(parent.StratifiedGroupKFold(n_splits=5).split(data, event, data.patient_id))


def predict_shuffled(data, model, mode, rng):
    predictions = np.full(len(data), np.nan)
    changed = np.zeros(len(data), dtype=bool)
    for train_idx, test_idx in split_indices(data, mode):
        train = shuffle_outcomes(data.iloc[train_idx], rng)
        test = shuffle_outcomes(data.iloc[test_idx], rng)
        assert set(train.patient_id).isdisjoint(test.patient_id)
        changed[test_idx] = test.f4_n_prior_term_60m.to_numpy() != data.iloc[test_idx].f4_n_prior_term_60m.to_numpy()
        state = parent.fit_model_state(model, train, ARMS["T4_prior_outcomes"], seed=2026,
                                       device="cpu", horizon=parent.HORIZON)
        predictions[test_idx], _ = parent.predict_model_state(state, test)
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete negative-control predictions")
    return predictions, changed.sum()


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = enrich(data[data.is_strict_6h_manifest].reset_index(drop=True),
                  pd.concat([holter, zenodo], ignore_index=True))
    rng = np.random.default_rng(2026)
    rows = []
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        for mode in MODES:
            reference = parent.eval_cv_predictions(data, model, ARMS["T3_resolved_count"], mode)
            observed = parent.eval_cv_predictions(data, model, ARMS["T4_prior_outcomes"], mode)
            reference_auc, reference_brier = score(data, reference, mode), score(data, reference, mode, 1)
            observed_auc = score(data, observed, mode) - reference_auc
            observed_brier = score(data, observed, mode, 1) - reference_brier
            aucs, briers, changed = [], [], []
            for _ in range(50):
                prediction, n_changed = predict_shuffled(data, model, mode, rng)
                aucs.append(score(data, prediction, mode) - reference_auc)
                briers.append(score(data, prediction, mode, 1) - reference_brier)
                changed.append(n_changed)
            rows.append(dict(model=model, validation=mode, shuffles=50, episodes=len(data),
                             patients=data.patient_id.nunique(), observed_auroc_delta=observed_auc,
                             shuffle_auroc_median=np.median(aucs), shuffle_auroc_min=np.min(aucs),
                             shuffle_auroc_max=np.max(aucs), observed_brier_delta=observed_brier,
                             shuffle_brier_median=np.median(briers), shuffle_brier_min=np.min(briers),
                             shuffle_brier_max=np.max(briers), median_test_counts_changed=np.median(changed)))
            print(f"Completed {model} {mode}", flush=True)
    out = Path(__file__).resolve().parents[1] / "results/history_depth_negative_control.csv"
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
