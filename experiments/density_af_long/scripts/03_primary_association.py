"""HC3 linear association and exact bounded-outcome coefficient limits."""
import numpy as np
from scipy.stats import t


def hc3(y, design, alpha=0.05):
    y = np.asarray(y, dtype=float)
    design = np.asarray(design, dtype=float)
    n, p = design.shape
    if y.shape != (n,) or n <= p or not np.isfinite(design).all() or not np.isfinite(y).all():
        raise ValueError("Invalid design or outcome")
    q, r = np.linalg.qr(design, mode="reduced")
    if np.linalg.matrix_rank(design) < p:
        raise ValueError("Rank-deficient design")
    hat = np.sum(q*q, axis=1)
    if np.any(hat >= 1 - 1e-12):
        raise ValueError("HC3 undefined at unit leverage")
    coefficient = np.linalg.solve(r, q.T @ y)
    residual = y - design @ coefficient
    if np.linalg.norm(residual) <= np.finfo(float).eps * max(1., np.linalg.norm(y)) * n:
        raise ValueError("Residual variation is numerically zero")
    influence = np.linalg.solve(r, q.T) * (residual / (1-hat))
    covariance = influence @ influence.T
    se = np.sqrt(np.diag(covariance))
    if np.any(~np.isfinite(se)) or np.any(se <= 0):
        raise ValueError("HC3 uncertainty is not estimable")
    quantile = t.ppf(1-alpha/2, n-p)
    return coefficient, se, np.column_stack((coefficient-quantile*se, coefficient+quantile*se))


def coefficient_bounds(design, lower, upper):
    design = np.asarray(design, dtype=float)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (design.shape[0] != len(lower) or lower.shape != upper.shape
            or np.any(lower > upper) or np.linalg.matrix_rank(design) < design.shape[1]):
        raise ValueError("Invalid bounds or design")
    residual = design[:, -1] - design[:, :-1] @ np.linalg.lstsq(
        design[:, :-1], design[:, -1], rcond=None)[0]
    weights = residual / (residual @ residual)
    return (weights @ np.where(weights >= 0, lower, upper),
            weights @ np.where(weights >= 0, upper, lower))


def restricted_wild_pvalue(y, design, draws, seed):
    y = np.asarray(y, dtype=float)
    design = np.asarray(design, dtype=float)
    coef, se, _ = hc3(y, design)
    q, _ = np.linalg.qr(design[:, :-1], mode="reduced")
    hat = (q*q).sum(axis=1)
    if np.any(hat >= 1 - 1e-12):
        raise ValueError("Restricted model has unit leverage")
    fitted = q @ (q.T @ y)
    scaled = (y - fitted) / (1 - hat)
    rng = np.random.default_rng(seed)
    exceed, failed = 0, 0
    for _ in range(draws):
        sample = fitted + scaled * rng.choice([-1., 1.], len(y))
        try:
            b, s, _ = hc3(sample, design)
            exceed += abs(b[-1] / s[-1]) >= abs(coef[-1] / se[-1])
        except (ValueError, np.linalg.LinAlgError):
            failed += 1
    if failed / draws > .01:
        raise ValueError("Wild bootstrap failure rate exceeds 1%")
    return (1 + exceed) / (1 + draws - failed), failed
