"""Score censoring-weighted calibration and precision-recall from saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
import statsmodels.api as sm

from run_matched import HORIZONS, evaluate, weight_outcomes
from ambulatory_prediction_metrics import METRICS, prediction_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    frame = pd.read_parquet(out / "held_out_predictions.parquet")
    evaluate(frame, patient_balanced=True).to_csv(out / "patient_balanced_results.csv", index=False)
    keys = ["protocol", "model", "spec", "population"]
    records = []
    for labels, group in frame.groupby(keys):
        for cohort, subset in [("Pooled", group), *group.groupby("cohort")]:
            for horizon in HORIZONS.astype(int):
                scored = weight_outcomes(subset, horizon).query("weight > 0")
                y = scored.event.to_numpy()
                weight = scored.weight.to_numpy()
                risk = scored[f"risk_{horizon}"].to_numpy()
                if np.unique(y).size < 2:
                    continue
                values = dict(zip(METRICS, prediction_metrics(y, risk, weight)))
                z = logit(np.clip(risk, 1e-6, 1 - 1e-6))
                intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                                   freq_weights=weight, offset=z).fit().params[0]
                slope = np.nan
                if np.ptp(z) > 1e-9:
                    fit = sm.GLM(y, sm.add_constant(z), family=sm.families.Binomial(),
                                 freq_weights=weight).fit()
                    if fit.converged:
                        slope = fit.params[1]
                records.append(dict(zip(keys, labels)) | dict(
                    cohort=cohort, horizon=horizon, episodes=len(subset),
                    mean_predicted=np.average(risk, weights=weight),
                    observed=np.average(y, weights=weight),
                    calibration_intercept=intercept, calibration_slope=slope,
                    ap_termination=values["ap_termination"], ap_persistence=values["ap_persistence"]))
    pd.DataFrame(records).to_csv(out / "calibration_and_precision_recall.csv", index=False)


if __name__ == "__main__":
    main()
