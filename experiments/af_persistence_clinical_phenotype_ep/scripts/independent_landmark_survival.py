"""Independent left-truncated survival comparators."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def fit_independent(exit_time, event, entry, family):
    event = event.astype(bool)
    if family == "exponential":
        rate = event.sum() / (exit_time - entry).sum()
        log_likelihood = event.sum() * np.log(rate) - rate * (exit_time - entry).sum()
        return log_likelihood, 1, float(-np.expm1(-rate)), True
    if family == "piecewise_exponential":
        bounds = np.array([0, 0.25, 1, 4, np.inf])
        def exposure(lower, upper):
            return np.maximum(0, np.minimum(upper[:, None], bounds[1:])
                              - np.maximum(lower[:, None], bounds[:-1]))

        at_risk = exposure(entry, exit_time).sum(axis=0)
        event_bins = np.searchsorted(bounds[1:-1], exit_time[event], side="right")
        counts = np.bincount(event_bins, minlength=len(at_risk))
        rates = np.divide(counts, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
        log_likelihood = np.dot(counts[counts > 0], np.log(rates[counts > 0])) - np.dot(at_risk, rates)
        probability = -np.expm1(-(exposure(entry, entry + 1) @ rates))
        return log_likelihood, int((at_risk > 0).sum()), probability.mean(), True

    def components(time, shape_or_location, scale):
        if family == "lognormal":
            z = (np.log(time) - shape_or_location) / scale
            return norm.logpdf(z) - np.log(time * scale), norm.logsf(z)
        if family == "loglogistic":
            log_ratio = np.log(time / scale)
            log_survival = -np.logaddexp(0, shape_or_location * log_ratio)
            log_hazard = np.log(shape_or_location / scale) + (shape_or_location - 1) * log_ratio + log_survival
            return log_hazard + log_survival, log_survival
        raise ValueError(f"Unknown family: {family}")

    def objective(params):
        location = params[0] if family == "lognormal" else np.exp(params[0])
        scale = np.exp(params[1])
        log_pdf, log_sf = components(exit_time, location, scale)
        _, log_entry = components(entry, location, scale)
        return -(np.where(event, log_pdf, log_sf) - log_entry).sum()

    fit = minimize(objective, [0, 0], method="L-BFGS-B", bounds=[(-8, 8), (-6, 6)])
    location = fit.x[0] if family == "lognormal" else np.exp(fit.x[0])
    _, start = components(entry, location, np.exp(fit.x[1]))
    _, end = components(entry + 1, location, np.exp(fit.x[1]))
    return -fit.fun, 2, float(-np.expm1(end - start).mean()), bool(fit.success)
