"""ADEMP pilot: cluster-robust Cox coverage under known exponential hazards."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


def simulate(rng, beta, shared_frailty):
    patients, episodes = 80, 4
    groups = np.repeat(np.arange(patients), episodes)
    density = rng.normal(size=patients * episodes)
    burden = rng.normal(size=patients * episodes)
    frailty = rng.normal(size=patients)[groups] if shared_frailty else np.zeros(len(groups))
    event_rate = np.exp(beta * density + .35 * burden + .7 * frailty)
    censor_rate = .30 * np.exp(.8 * frailty) if shared_frailty else np.full(len(groups), .30)
    event_time = rng.exponential(1 / event_rate)
    censor_time = rng.exponential(1 / censor_rate)
    return groups, density, burden, np.minimum(event_time, censor_time), (event_time <= censor_time).astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    scenarios = [("null_independent_censoring", 0., False), ("positive_independent_censoring", .35, False), ("null_shared_frailty_informative_censoring", 0., True)]
    results, failures = [], []
    for scenario, beta, frailty in scenarios:
        for rep in range(args.replicates):
            groups, density, burden, time, event = simulate(rng, beta, frailty)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    frame = pd.DataFrame({"time": time, "event": event, "patient": groups, "density": density, "burden": burden})
                    fit = CoxPHFitter().fit(frame, duration_col="time", event_col="event", cluster_col="patient", robust=True)
                estimate, se = float(fit.params_["density"]), float(fit.standard_errors_["density"])
                if not np.isfinite(estimate) or not np.isfinite(se) or se <= 0:
                    raise ValueError("nonfinite estimate or standard error")
                results.append({"scenario": scenario, "replicate": rep, "estimate": estimate, "se": se,
                                "covers_conditional_beta": estimate-1.96*se <= beta <= estimate+1.96*se,
                                "rejects_zero": abs(estimate) > 1.96*se, "events": int(event.sum())})
            except Exception as exc:
                failures.append({"scenario": scenario, "replicate": rep, "error": f"{type(exc).__name__}: {exc}"})
        print(f"{scenario}: {args.replicates} attempts complete", flush=True)
    result = pd.DataFrame(results)
    result.to_csv(args.output / "SIMULATION_COX_DRAWS.csv", index=False)
    pd.DataFrame(failures, columns=["scenario", "replicate", "error"]).to_csv(args.output / "SIMULATION_COX_FAILURES.csv", index=False)
    summaries = []
    for scenario, beta, frailty in scenarios:
        d = result[result.scenario == scenario]
        coverage, rejection = d.covers_conditional_beta.mean(), d.rejects_zero.mean()
        summaries.append({"scenario": scenario, "conditional_beta": beta, "attempted": args.replicates, "valid": len(d),
                          "failures": sum(f["scenario"] == scenario for f in failures), "mean_estimate": d.estimate.mean(),
                          "mean_minus_conditional_beta": d.estimate.mean()-beta, "coverage_conditional_beta": coverage,
                          "coverage_mcse": np.sqrt(coverage*(1-coverage)/len(d)), "rejects_zero": rejection,
                          "rejection_mcse": np.sqrt(rejection*(1-rejection)/len(d)), "mean_events": d.events.mean(),
                          "frailty_note": "null density is independent of frailty; nonzero marginal effects need not equal conditional beta" if frailty else "conditional and marginal effect coincide"})
    pd.DataFrame(summaries).to_csv(args.output / "SIMULATION_COX_SUMMARY.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
