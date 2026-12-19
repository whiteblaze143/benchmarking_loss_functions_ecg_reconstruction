"""Replay the parent 24-hour LOCO contrast with matching aggregate uncertainty."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from macro_bootstrap import paired_macro_bootstrap

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "af_density_multiday_termination/scripts"))
parent = importlib.import_module("03_multiscale_prediction_and_robustness")


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = data.dropna(subset=["density_strict100_6h", "density_strict100_24h"]).reset_index(drop=True)
    data["w6h_burden"] = data.burden_full_6h
    data["w6h_density_fill"] = data.density_strict100_6h
    data["delta_scale"] = data.density_strict100_6h - data.density_strict100_24h
    time = np.maximum(data.remaining_sec.to_numpy(), 1e-3)
    event = data.terminated.to_numpy(int)
    cohort, patient = data.cohort.to_numpy(), data.patient_id.to_numpy()
    regime = "Matched_24h_100pct_LOCO"
    frozen = pd.read_csv(root / "af_density_multiday_termination/results/multiscale_prediction_benchmark.csv")
    frozen = frozen[frozen.regime == regime].set_index(["model", "arm"])
    short = ["burden_full_6h", "w6h_zero", "density_strict100_6h"]
    long = ["burden_full_24h", "density_strict100_24h"]
    history = parent.LOCKED_ARMS["A5_ConvHistory_Pers"]
    arms = {
        "A_Short6h_BurdenDensity": short,
        "B_LongW_BurdenDensity": long,
        "C_Joint_Short_Long": short + long,
        "E_ConvPers_A5": history,
        "F_E_plus_Short6h_Density": history + short[-1:],
        "G_E_plus_LongW_Density": history + long[-1:],
        "H_E_plus_Multiscale_Density": history + short[-1:] + long[-1:] + ["delta_scale"],
    }
    repetitions = 2200
    rows = []
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        predictions = {arm: parent.eval_cv_predictions(data, model, cols, "LOCO")
                       for arm, cols in arms.items()}

        def outcomes(idx):
            return parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)[1:]

        def auc(pred, idx, outcome, weight):
            return parent.fast_weighted_auroc_and_briers(outcome, weight, pred[idx])[0]

        estimates = {}
        for arm, pred in predictions.items():
            values = []
            for label in np.unique(cohort):
                idx = np.flatnonzero(cohort == label)
                values.append(auc(pred, idx, *outcomes(idx)))
            estimates[arm] = np.mean(values)
            np.testing.assert_allclose(estimates[arm], frozen.loc[(model, arm), "auroc_corrected"],
                                       rtol=0, atol=1e-12)

        for comp_arm in arms:
            if comp_arm.startswith(("A_", "E_")):
                continue
            ref_arm = "A_Short6h_BurdenDensity" if comp_arm.startswith(("B_", "C_")) else "E_ConvPers_A5"

            def score(idx, _cohort_index):
                outcome, weight = outcomes(idx)
                if len(np.unique(outcome[weight > 0])) < 2:
                    return np.nan
                return (auc(predictions[comp_arm], idx, outcome, weight)
                        - auc(predictions[ref_arm], idx, outcome, weight))

            point, lo, hi, direction, valid = paired_macro_bootstrap(
                cohort, patient, score, repetitions=repetitions)
            np.testing.assert_allclose(point, frozen.loc[(model, comp_arm), "delta_vs_E_A5"],
                                       rtol=0, atol=1e-12)
            rows.append(dict(regime=regime, model=model, reference_arm=ref_arm,
                             comparison_arm=comp_arm, metric="AUROC_60m", aggregation="cohort_macro",
                             uncertainty="fixed_loco_predictions", episodes=len(data),
                             patients=data.patient_id.nunique(), cohorts=data.cohort.nunique(),
                             estimate_reference=estimates[ref_arm], estimate_comparison=estimates[comp_arm],
                             delta=point, ci_lower=lo, ci_upper=hi,
                             bootstrap_direction_proportion=direction,
                             valid_replicates=valid, invalid_replicates=repetitions - valid))
    pd.DataFrame(rows).to_csv(Path(__file__).resolve().parents[1] / "results/loco_uncertainty_replay.csv", index=False)


if __name__ == "__main__":
    main()
