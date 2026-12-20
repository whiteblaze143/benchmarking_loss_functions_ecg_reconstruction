"""Summarize censoring weights and floor sensitivity using saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from af_audit.metrics import weighted_auroc


def weights(times, events, horizon, floor):
    km = KaplanMeierFitter().fit(times, event_observed=1-events)
    table = km.survival_function_.iloc[:, 0]
    knots, survival = table.index.to_numpy(float), table.to_numpy(float)
    def survival_at(query, left):
        idx = np.searchsorted(knots, query, side="left" if left else "right")-1
        return np.where(idx < 0, 1.0, survival[np.maximum(idx, 0)])
    case = (events == 1) & (times <= horizon)
    control = (~case) & (times >= horizon)
    at_boundary = control & (events == 0) & (times == horizon)
    beyond = control & ~at_boundary
    y = np.full(len(times), np.nan)
    w = np.zeros(len(times))
    y[case], y[control] = 1., 0.
    w[case] = 1 / np.maximum(floor, survival_at(times[case], True))
    w[beyond] = 1 / np.maximum(floor, survival_at(np.full(beyond.sum(), horizon), False))
    w[at_boundary] = 1 / np.maximum(floor, survival_at(np.full(at_boundary.sum(), horizon), True))
    return y, w, float(survival_at(np.array([horizon]), False)[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [(args.audit, 1, "immediate"), *[(args.audit / "tau30s_primary", h, "sustained30") for h in (1, 2, 4, 6)]]
    rows = []
    for directory, hours, endpoint in cases:
        frame = pd.read_parquet(directory / f"exp4_loco_predictions_ALL_EPISODES_clockB_{hours}h.parquet")
        for cohort, group in frame.groupby("cohort"):
            t, e = group.resid_s.to_numpy(float), group.terminated.to_numpy(int)
            for floor in [0.001, 0.05]:
                y, w, g_h = weights(t, e, hours * 3600, floor)
                known = w > 0
                for model in ["M3_conventional_history", "M4_history_plus_causal_counts"]:
                    p = group[f"prob_lr_{model}"].to_numpy(float)
                    rows.append({"endpoint": endpoint, "hours": hours, "cohort": cohort, "floor": floor,
                                 "model": model, "episodes": len(group), "patients": group.patient_id.nunique(),
                                 "censored_before_horizon": int((~known).sum()), "censor_survival_at_horizon": g_h,
                                 "max_weight": w.max(), "effective_episodes": w.sum()**2 / (w @ w),
                                 "auroc": weighted_auroc(y, p, w),
                                 "standard_brier": float(np.sum(w[known]*(y[known]-p[known])**2)/len(group))})
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
