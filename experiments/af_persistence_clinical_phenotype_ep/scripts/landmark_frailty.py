"""Shared gamma frailty conditional on a specified set of landmark entries."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def log_gamma_moment_laplace(events, exposure, theta):
    """log E[Z**events exp(-Z exposure)], Z ~ Gamma(1/theta, rate=1/theta)."""
    events = np.asarray(events, dtype=int)
    if theta == 0:
        return -np.asarray(exposure)
    terms = np.r_[0.0, np.cumsum(np.log1p(theta * np.arange(events.max())))]
    return terms[events] - (1 / theta + events) * np.log1p(theta * exposure)


def weibull_log_likelihood(shape, scale, theta, exit_time, event, entry, patient,
                           include_count_process=None):
    """Selected-entry likelihood, or joint Poisson count and full durations."""
    h_exit = (exit_time / scale) ** shape
    h_entry = (entry / scale) ** shape
    log_hazard = np.log(shape / scale) + (shape - 1) * np.log(exit_time / scale)
    if include_count_process is None:
        events = np.bincount(patient, weights=event).astype(int)
        exits = np.bincount(patient, weights=h_exit)
        entries = np.bincount(patient, weights=h_entry)
        integrated = (log_gamma_moment_laplace(events, exits, theta)
                      - log_gamma_moment_laplace(np.zeros_like(events), entries, theta))
        return np.dot(event, log_hazard) + integrated.sum()

    counts, rate = include_count_process
    if np.any(entry):
        raise ValueError("The joint count likelihood requires full, untruncated durations")
    events = np.bincount(patient, weights=event, minlength=len(counts)).astype(int)
    exits = np.bincount(patient, weights=h_exit, minlength=len(counts))
    count_term = counts * np.log(rate) - gammaln(counts + 1)
    integrated = log_gamma_moment_laplace(events + counts, exits + rate, theta)
    return np.dot(event, log_hazard) + (integrated + count_term).sum()


def fit_weibull(exit_time, event, entry, patient, *, mode="selected_entry", counts=None):
    if mode not in {"selected_entry", "no_frailty", "joint_counts"}:
        raise ValueError(f"Unknown likelihood: {mode}")
    if np.any(exit_time <= entry) or np.any(entry < 0):
        raise ValueError("All exit times must follow nonnegative landmark entry")
    if counts is None:
        _, patient = np.unique(patient, return_inverse=True)
    if (mode == "joint_counts") != (counts is not None):
        raise ValueError("Counts are required only for the joint-count likelihood")

    def objective(log_params):
        params = np.exp(log_params)
        shape, scale = params[:2]
        theta = 0.0 if mode == "no_frailty" else params[2]
        process = (counts, params[3]) if mode == "joint_counts" else None
        return -weibull_log_likelihood(shape, scale, theta, exit_time, event, entry, patient, process)

    base = [0.0, np.log(np.median(exit_time))]
    bounds = [(-3, 3), (-9, 9)]
    if mode != "no_frailty":
        base.append(-1.0)
        bounds.append((-10, 4))
    if mode == "joint_counts":
        base.append(np.log(np.mean(counts)))
        bounds.append((-8, 8))
    starts = [[offset, *base[1:]] for offset in (-0.4, 0.0, 0.4)]
    if mode == "selected_entry":
        independent = fit_weibull(exit_time, event, entry, patient, mode="no_frailty")
        null_start = np.log([independent["shape"], independent["scale_hours"]]).tolist()
        starts.extend([null_start + [log_theta] for log_theta in (-10, -4, -1, 1)])
    fits = [minimize(objective, start, bounds=bounds, method="L-BFGS-B") for start in starts]
    result = min(fits, key=lambda fit: fit.fun)
    if mode == "selected_entry" and independent["log_likelihood"] >= -result.fun:
        return dict(independent, theta_at_lower_bound=True)
    values = np.exp(result.x)
    return dict(shape=values[0], scale_hours=values[1],
                theta=0.0 if mode == "no_frailty" else values[2],
                count_rate=values[3] if mode == "joint_counts" else np.nan,
                log_likelihood=-result.fun, converged=bool(result.success),
                theta_at_lower_bound=bool(mode != "no_frailty" and result.x[2] <= -9.999))


def termination_probabilities(shape, scale, theta, entry, horizon, patient, frailty=1.0):
    """Conditional-on-frailty, single-entry marginal, and cluster-entry marginal."""
    entry_hazard = (entry / scale) ** shape
    increment = ((entry + horizon) / scale) ** shape - entry_hazard
    conditional = -np.expm1(-frailty * increment)
    if theta == 0:
        marginal = conditional
        cluster_marginal = conditional
    else:
        _, codes = np.unique(patient, return_inverse=True)
        cluster_entry = np.bincount(codes, weights=entry_hazard)[codes]
        marginal = -np.expm1(-np.log1p(theta * increment / (1 + theta * entry_hazard)) / theta)
        cluster_marginal = -np.expm1(-np.log1p(theta * increment / (1 + theta * cluster_entry)) / theta)
    return conditional, marginal, cluster_marginal
