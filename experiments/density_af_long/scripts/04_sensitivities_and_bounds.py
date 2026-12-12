"""Prespecified secondary designs and fractional-response marginal effect."""
import numpy as np
import statsmodels.api as sm


def fixed_design(burden, state, density, runs, state_age_seconds, longest_af_seconds):
    B, S, D, C, A, M = (np.asarray(x, dtype=float) for x in
                        (burden, state, density, runs, state_age_seconds, longest_af_seconds))
    if B.ndim != 1 or not np.isfinite(B).all() or not all(x.shape == B.shape and np.isfinite(x).all() for x in (S, D, C, A, M)):
        raise ValueError("Features must be finite and aligned")
    if np.any(C < 0) or np.any(A < 0) or np.any(M < 0):
        raise ValueError("Counts and durations must be nonnegative")
    base = np.column_stack((np.ones(len(B)), B, S))
    primary = np.column_stack((base, D / .1))
    return {
        "A0": base,
        "A1": primary,
        "A2": np.column_stack((primary, (B - B.mean())**2)),
        "A3": np.column_stack((primary, np.log1p(C), np.log1p(A / 3600))),
        "A4": np.column_stack((primary, np.log1p(M / 3600), np.log1p(A / 3600))),
    }


def fractional_average_derivative(y, X):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if (y.ndim != 1 or X.ndim != 2 or len(y) != len(X) or
            not np.isfinite(y).all() or not np.isfinite(X).all() or
            np.any((y < 0) | (y > 1)) or np.linalg.matrix_rank(X) < X.shape[1]):
        raise ValueError("Invalid fractional outcomes or rank-deficient design")
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
    if not fit.converged or not np.isfinite(fit.params).all():
        raise ValueError("Fractional-response fit did not converge")
    probabilities = fit.predict()
    # Saturated fitted probabilities indicate (quasi-)complete separation: SAP says not estimable.
    if np.any(probabilities < 1e-6) or np.any(probabilities > 1 - 1e-6) or not np.isfinite(fit.bse).all():
        raise ValueError("Fractional-response separation or degenerate fit; not estimable")
    return 100 * np.mean(probabilities * (1-probabilities) * fit.params[-1])
