"""Patient influence with separate six-hour and long-window burden arms."""
from pathlib import Path

import numpy as np
import pandas as pd

from replay_predictive_uncertainty import parent


def arm_features(density, burden):
    base = parent.LOCKED_ARMS["A5_ConvHistory_Pers"]
    return {
        "locked_A5": base,
        "A5_plus_long_density": base + [density],
        "A5_replace_short_burden": [burden if col == "w6h_burden" else col for col in base],
        "A5_plus_long_burden": base + [burden],
        "A5_plus_long_burden_density": base + [burden, density],
    }


def assign_folds(data):
    case = (data["E"] == 1) & (data["T"] <= parent.HORIZON)
    groups = data.patient_id
    folds = np.full(len(data), -1)
    for fold, (_, test) in enumerate(parent.StratifiedGroupKFold(n_splits=5).split(data, case, groups)):
        folds[test] = fold
    assert (folds >= 0).all()
    return folds


def predict(data, columns):
    estimates = np.full(len(data), np.nan)
    for fold in sorted(data.fold.unique()):
        test = data.fold.eq(fold).to_numpy()
        train = data.loc[~test].reset_index(drop=True)
        target = data.loc[test].reset_index(drop=True)
        assert set(train.patient_id).isdisjoint(target.patient_id)
        model = parent.fit_model_state("M03_RegDiscreteLogit", train, columns,
                                       seed=2026, device="cpu", horizon=parent.HORIZON)
        estimates[test], _ = parent.predict_model_state(model, target)
    if not np.isfinite(estimates).all():
        raise ValueError("Missing held-out predictions")
    return estimates


def association(data):
    fit = parent.fit_cox(data, ["d10", "b10"], strata_col="cohort")
    if fit is None or "d10" not in fit[2]:
        return np.nan
    return float(fit[0].params_["d10"])


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data["T"] = data.remaining_sec.clip(lower=1e-3)
    data["E"] = data.terminated.astype(int)
    data["w6h_burden"] = data.burden_full_6h
    masks = {
        "24h_100pct": (data.density_strict100_6h.notna() & data.density_strict100_24h.notna(),
                       "density_strict100_24h", "burden_full_24h"),
        "48h_95pct": ((data.unk_frac_6h <= 0.05) & (data.unk_frac_48h <= 0.05)
                      & data.density_unk_as_nonaf_48h.notna(),
                      "density_unk_as_nonaf_48h", "burden_full_48h"),
    }
    predictions, associations = [], []
    for window, (mask, density, burden) in masks.items():
        base = data[mask].copy().reset_index(drop=True)
        base["fold"] = assign_folds(base)
        base["d10"], base["b10"] = base[density] / 0.1, base[burden] / 0.1
        # Stable ordering keeps tied episode counts in their original manifest order.
        ranked = base.groupby("patient_id", sort=False).size().sort_values(ascending=False, kind="stable")
        scenarios = {"all": 0, "top_1": 1, "top_2": 2, "top_3": 3,
                     "top_5pct": int(np.ceil(0.05 * len(ranked))),
                     "top_10pct": int(np.ceil(0.10 * len(ranked)))}
        full_beta = association(base)
        leave_out = np.array([association(base[base.patient_id != patient]) for patient in ranked.index])
        valid = leave_out[np.isfinite(leave_out)]
        for q, beta in zip((0, 0.25, 0.5, 0.75, 1), np.quantile(valid, [0, 0.25, 0.5, 0.75, 1])):
            associations.append(dict(window=window, quantile=q, full_log_hr=full_beta,
                                     leave_out_log_hr=beta, valid_refits=len(valid),
                                     failed_refits=len(ranked) - len(valid)))

        scores_by_count = {}
        for scenario, count in scenarios.items():
            if count not in scores_by_count:
                sub = base[~base.patient_id.isin(ranked.index[:count])].reset_index(drop=True)
                _, outcome, weights = parent.corrected_ipcw_B_numpy(
                    sub["T"].to_numpy(), sub["E"].to_numpy(), parent.HORIZON)
                patient_counts = sub.groupby("patient_id").patient_id.transform("size").to_numpy()
                scores = []
                for arm, columns in arm_features(density, burden).items():
                    probability = predict(sub, columns)
                    for metric, evaluation_weights in [("episode_pooled", weights),
                                                        ("patient_balanced", weights / patient_counts)]:
                        auc = parent.fast_weighted_auroc_and_briers(outcome, evaluation_weights, probability)[0]
                        scores.append(dict(arm=arm, aggregation=metric, auroc=auc,
                                           episodes=len(sub), patients=sub.patient_id.nunique(),
                                           events_60min=int(outcome.sum())))
                ref = {row["aggregation"]: row["auroc"] for row in scores if row["arm"] == "locked_A5"}
                for row in scores:
                    row["delta_vs_locked_A5"] = row["auroc"] - ref[row["aggregation"]]
                log_hr = association(sub)
                scores_by_count[count] = scores, log_hr
            scores, log_hr = scores_by_count[count]
            associations.append(dict(window=window, exclusion=scenario, full_log_hr=full_beta,
                                     exclusion_log_hr=log_hr, excluded_patients=count))
            predictions.extend(dict(window=window, exclusion=scenario, excluded_patients=count, **row)
                               for row in scores)
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(predictions).to_csv(out / "patient_influence_prediction.csv", index=False)
    pd.DataFrame(associations).to_csv(out / "patient_influence_association.csv", index=False)


if __name__ == "__main__":
    main()
