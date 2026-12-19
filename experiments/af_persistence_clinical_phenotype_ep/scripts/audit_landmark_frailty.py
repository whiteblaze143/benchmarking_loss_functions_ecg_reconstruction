"""Simulation and selected-entry sensitivity for AF duration dependence."""
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from independent_landmark_survival import fit_independent
from landmark_frailty import fit_weibull, termination_probabilities
from replay_predictive_uncertainty import parent


def simulate(seed, shape, theta, design, n=350):
    rng = np.random.default_rng(seed)
    scale, landmark = 0.9, 0.2
    if design == "selected_nominated":
        counts = rng.integers(2, 7, size=n)
        # Under this design the sampled clusters have all nominated episodes alive at entry.
        rate = 1 / theta + counts * (landmark / scale) ** shape if theta else None
        z = rng.gamma(1 / theta, 1 / rate) if theta else np.ones(n)
    else:
        z = rng.gamma(1 / theta, theta, size=n) if theta else np.ones(n)
        counts = rng.poisson(5 * z)
        landmark = 0.0
    patient = np.repeat(np.arange(n), counts)
    entry = np.full(len(patient), landmark)
    onset_hazard = (entry / scale) ** shape
    failure = scale * (onset_hazard + rng.exponential(size=len(patient)) / z[patient]) ** (1 / shape)
    censor = entry + rng.uniform(0.4, 2.4, size=len(patient))
    event = failure <= censor
    exit_time = np.minimum(failure, censor)
    return exit_time, event, entry, patient, counts


def simulate_rows():
    for shape, theta, design in [
        (0.7, 0.6, "selected_nominated"), (1.0, 0.6, "selected_nominated"),
        (1.4, 0.6, "selected_nominated"), (1.0, 0.0, "selected_nominated"),
        (1.0, 0.6, "informative_opportunity_count"),
    ]:
        for replicate in range(16):
            time, event, entry, patient, count = simulate(200 + replicate, shape, theta, design)
            fits = ["selected_entry", "no_frailty"] if design == "selected_nominated" else ["joint_counts"]
            for mode in fits:
                result = fit_weibull(time, event, entry, patient, mode=mode,
                                      counts=count if mode == "joint_counts" else None)
                yield dict(design=design, true_shape=shape, true_theta=theta, replicate=replicate,
                           modeled_likelihood=mode, **result)
            if design == "informative_opportunity_count":
                selection = time > 0.2
                result = fit_weibull(time[selection], event[selection], np.full(selection.sum(), 0.2),
                                      patient[selection])
                yield dict(design=design, true_shape=shape, true_theta=theta, replicate=replicate,
                           modeled_likelihood="selected_entry_ignoring_count_process", **result)


def real_rows():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = data[data.is_strict_6h_manifest]
    for cohort, sample in [("ALL", data), *data.groupby("cohort")]:
        for minutes in (6, 12, 30, 60, 120):
            at_risk = sample[sample.dur_sec > minutes * 60]
            if at_risk.patient_id.nunique() < 5:
                continue
            exit_time = at_risk.dur_sec.to_numpy() / 3600
            event = at_risk.terminated.to_numpy()
            patient = at_risk.patient_id.to_numpy()
            entry = np.full(len(at_risk), minutes / 60)
            size = at_risk.groupby("patient_id").patient_id.transform("size").to_numpy()
            km = 1 - KaplanMeierFitter().fit(exit_time - entry, event).predict(1.0)
            for family in ("exponential", "lognormal", "loglogistic", "piecewise_exponential"):
                ll, n_params, probability, converged = fit_independent(exit_time, event, entry, family)
                yield dict(cohort=cohort, landmark_minutes=minutes, mode=family,
                           episodes=len(at_risk), patients=at_risk.patient_id.nunique(),
                           terminations_all_followup=int(event.sum()), observed_km_termination_1h=km,
                           single_entry_marginal_termination_1h=probability, log_likelihood=ll,
                           aic=2 * (n_params - ll), converged=converged)
            for mode in ("no_frailty", "selected_entry"):
                result = fit_weibull(exit_time, event, entry, patient, mode=mode)
                cond, marginal, cluster = termination_probabilities(
                    result["shape"], result["scale_hours"], result["theta"], entry, 1.0, patient)
                yield dict(cohort=cohort, landmark_minutes=minutes, mode=mode,
                           episodes=len(at_risk), patients=at_risk.patient_id.nunique(),
                           terminations_all_followup=int(event.sum()), observed_km_termination_1h=km,
                           frailty_one_termination_1h=cond.mean(),
                           single_entry_marginal_termination_1h=marginal.mean(),
                           cluster_entry_marginal_termination_1h=cluster.mean(),
                           patient_balanced_cluster_termination_1h=np.average(cluster, weights=1 / size),
                           aic=2 * ((2 if mode == "no_frailty" else 3) - result["log_likelihood"]),
                           **result)


def main():
    out = Path(__file__).resolve().parents[1] / "results"
    simulations = pd.DataFrame(simulate_rows())
    grouped = simulations.groupby(["design", "true_shape", "true_theta", "modeled_likelihood"])
    grouped.agg(replicates=("replicate", "size"), converged=("converged", "sum"),
                median_shape=("shape", "median"), median_scale_hours=("scale_hours", "median"),
                median_theta=("theta", "median"), median_count_rate=("count_rate", "median"),
                lower_shape=("shape", lambda x: x.quantile(0.025)),
                upper_shape=("shape", lambda x: x.quantile(0.975))).reset_index().to_csv(
        out / "landmark_frailty_simulation.csv", index=False)
    pd.DataFrame(real_rows()).to_csv(out / "landmark_frailty_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
