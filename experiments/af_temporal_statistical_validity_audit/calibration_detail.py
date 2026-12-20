"""Calculate held-out calibration-in-the-large and descriptive calibration bins."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from censoring_weights import weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [(args.audit, 1, "immediate"), *[(args.audit / "tau30s_primary", h, "sustained30") for h in (1, 2, 4, 6)]]
    summaries, bins = [], []
    for directory, hours, endpoint in cases:
        frame = pd.read_parquet(directory / f"exp4_loco_predictions_ALL_EPISODES_clockB_{hours}h.parquet")
        for cohort, group in frame.groupby("cohort"):
            t, e = group.resid_s.to_numpy(float), group.terminated.to_numpy(int)
            y, w, _ = weights(t, e, hours * 3600, .001)
            for family in ["lr", "cox"]:
                for model in ["M3_conventional_history", "M4_history_plus_causal_counts", "M5_M4_plus_density"]:
                    p = np.clip(group[f"prob_{family}_{model}"].to_numpy(float), 1e-5, 1-1e-5)
                    known = w > 0
                    offset = np.log(p[known] / (1-p[known]))
                    status, intercept = "fit", np.nan
                    try:
                        fit = sm.GLM(y[known], np.ones(known.sum()), family=sm.families.Binomial(), freq_weights=w[known], offset=offset).fit()
                        intercept = float(fit.params[0])
                    except Exception as exc:
                        status = f"{type(exc).__name__}: {exc}"
                    summaries.append({"endpoint": endpoint, "hours": hours, "cohort": cohort, "family": family, "model": model,
                                      "episodes": len(group), "patients": group.patient_id.nunique(), "known": int(known.sum()),
                                      "weighted_observed": np.average(y[known], weights=w[known]),
                                      "weighted_predicted": np.average(p[known], weights=w[known]),
                                      "calibration_in_large_logit": intercept, "status": status})
                    edges = np.unique(np.quantile(p, np.linspace(0, 1, 6)))
                    group_id = np.searchsorted(edges[1:-1], p, side="right")
                    for bin_id in range(max(1, len(edges)-1)):
                        member = group_id == bin_id
                        observed = member & known
                        n_patients = group.patient_id.iloc[np.flatnonzero(member)].nunique()
                        observed_patients = group.patient_id.iloc[np.flatnonzero(observed)].nunique()
                        publish_mean = observed_patients >= 10
                        bins.append({"endpoint": endpoint, "hours": hours, "cohort": cohort, "family": family, "model": model,
                                     "bin": bin_id+1, "episodes": int(member.sum()), "patients": n_patients,
                                     "known": int(observed.sum()), "known_patients": observed_patients,
                                     "mean_predicted": np.average(p[observed], weights=w[observed]) if publish_mean else np.nan,
                                     "observed_ipcw": np.average(y[observed], weights=w[observed]) if publish_mean else np.nan,
                                     "suppressed": not publish_mean})
    pd.DataFrame(summaries).to_csv(args.output / "CALIBRATION_IN_LARGE.csv", index=False)
    pd.DataFrame(bins).to_csv(args.output / "CALIBRATION_BINS.csv", index=False)
    print(f"Wrote {len(summaries)} calibration summaries and {len(bins)} bins")


if __name__ == "__main__":
    main()
