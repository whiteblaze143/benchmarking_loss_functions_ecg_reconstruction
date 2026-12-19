"""Efron partial likelihood, ridge penalty and Breslow cumulative baseline.

Uses the same sample-standardized ridge penalty as the locked lifelines model.
Patient-cluster uncertainty comes from patient resampling. Point estimates and
cluster-sandwich inference are independently checked with lifelines.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def likelihood(x, time, event, strata, beta, penalty):
    n, p = x.shape
    value = -0.5 * penalty * np.dot(beta, beta)
    gradient = -penalty * beta.copy()
    information = np.eye(p) * penalty
    risk = 0.0
    first = np.zeros(p)
    second = np.zeros((p, p))
    i = 0
    while i < n:
        if i == 0 or strata[i] != strata[i - 1]:
            risk = 0.0
            first[:] = 0.0
            second[:, :] = 0.0
        j = i
        tied_risk = 0.0
        tied_first = np.zeros(p)
        tied_second = np.zeros((p, p))
        deaths = 0
        while j < n and strata[j] == strata[i] and time[j] == time[i]:
            linear = np.dot(x[j], beta)
            weight = np.exp(linear)
            risk += weight
            for a in range(p):
                first[a] += weight * x[j, a]
                for b in range(p):
                    second[a, b] += weight * x[j, a] * x[j, b]
            if event[j]:
                deaths += 1
                value += linear
                gradient += x[j]
                tied_risk += weight
                for a in range(p):
                    tied_first[a] += weight * x[j, a]
                    for b in range(p):
                        tied_second[a, b] += weight * x[j, a] * x[j, b]
            j += 1
        for step in range(deaths):
            fraction = step / deaths
            denominator = risk - fraction * tied_risk
            value -= np.log(denominator)
            mean = (first - fraction * tied_first) / denominator
            gradient -= mean
            information += (second - fraction * tied_second) / denominator - np.outer(mean, mean)
        i = j
    return value, gradient, information


@njit(cache=True)
def newton(x, time, event, strata, penalty):
    beta = np.zeros(x.shape[1])
    for iteration in range(50):
        value, gradient, information = likelihood(x, time, event, strata, beta, penalty)
        delta = np.linalg.solve(information, gradient)
        if np.max(np.abs(delta)) < 1e-8:
            return beta + delta, True
        step = 1.0
        accepted = False
        while step >= 1e-5:
            trial = beta + step * delta
            candidate, _, _ = likelihood(x, time, event, strata, trial, penalty)
            if np.isfinite(candidate) and candidate >= value - 1e-10:
                beta = trial
                accepted = True
                break
            step *= .5
        if not accepted:
            break
    return beta, False


class Cox:
    def __init__(self, x, time, event, strata, cap=None):
        x = np.asarray(x, dtype=float)
        time, event, strata = np.asarray(time), np.asarray(event), np.asarray(strata)
        if cap is not None:
            event = event & (time <= cap)
            time = np.minimum(time, cap)
        if not event.any():
            raise ValueError('no events')
        self.mean = x.mean(axis=0)
        sd = x.std(axis=0, ddof=1)
        self.active = sd > 1e-9
        if not self.active[0]:
            raise ValueError('constant density')
        self.sd = sd[self.active]
        order = np.lexsort((-time, strata))
        xx = np.ascontiguousarray(((x - self.mean)[:, self.active] / self.sd)[order])
        tt, ee, ss = time[order], event[order], strata[order]
        beta, converged = newton(xx, tt, ee, ss, len(x) * 1e-4)
        if not converged or not np.isfinite(beta).all():
            raise ValueError('Newton convergence')
        self.beta = np.zeros(x.shape[1])
        self.beta[self.active] = beta / self.sd
        self.loglik = likelihood(xx, tt, ee, ss, beta, len(x) * 1e-4)[0]
        self.baselines = {}
        for cohort in np.unique(strata):
            ix = ss == cohort
            t, e, weight = tt[ix], ee[ix], np.exp(xx[ix] @ beta)
            unique, start, inverse = np.unique(t, return_index=True, return_inverse=True)
            # Ascending unique time; sorted rows descend by time.
            risk = np.cumsum(weight)[start + np.bincount(inverse) - 1]
            deaths = np.bincount(inverse, weights=e)
            self.baselines[cohort] = unique, np.cumsum(deaths / risk)

    def cumulative(self, strata, times):
        strata, times = np.asarray(strata), np.atleast_1d(times)
        result = np.zeros((len(strata), len(times)))
        for cohort in np.unique(strata):
            t, hazard = self.baselines[cohort]
            ix = np.searchsorted(t, times, side='right') - 1
            result[strata == cohort] = np.where(ix < 0, 0., hazard[np.maximum(ix, 0)])
        return result

    def survival(self, x, strata, times):
        hazard = self.cumulative(strata, times)
        linear = (x - self.mean) @ self.beta
        with np.errstate(divide='ignore'):
            log_hazard = np.log(hazard) + linear[:, None]
        return np.exp(-np.exp(np.clip(log_hazard, -745, 700)))

    def standardized(self, x, strata, times, density_values):
        x = np.asarray(x)
        linear = (x - self.mean) @ self.beta - x[:, 0] * self.beta[0]
        baseline = self.cumulative(strata, times)
        with np.errstate(divide='ignore'):
            log_hazard = np.log(baseline) + linear[:, None]
        log_hazard = log_hazard[:, :, None] + np.asarray(density_values)[None, None, :] * self.beta[0]
        return (-np.expm1(-np.exp(np.clip(log_hazard, -745, 700)))).mean(axis=0)
