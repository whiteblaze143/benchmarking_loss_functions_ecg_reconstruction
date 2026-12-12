"""Outcome-blind design-support checks for one eligible row per patient."""
import numpy as np


def feasibility(patient_ids, burden, state, density, config):
    ids = np.asarray(patient_ids)
    B = np.asarray(burden, dtype=float)
    S = np.asarray(state, dtype=float)
    D = np.asarray(density, dtype=float)
    n = len(ids)
    if n == 0:
        return dict(n=0, state_counts=[0, 0], rank=0, scaled_rank=0, residual_density_sd=0.,
                    density_range=0., density_below_099=0, maximum_leverage=float("nan"),
                    vif_density=float("nan"), scaled_condition=float("nan"),
                    checks={k: False for k in ("patients", "state_counts", "rank", "residual_density_sd",
                                               "density_range", "density_below_099", "leverage", "residual_df")},
                    primary_eligible=False, caution=True, reason="zero_eligible_patients")
    if any(len(x) != n for x in (B, S, D)) or len(np.unique(ids)) != n:
        raise ValueError("Expected one aligned row per unique patient")
    if not all(np.isfinite(x).all() for x in (B, S, D)):
        raise ValueError("Eligibility inputs must be finite")
    if not ((B > 0) & (B < 1) & (D >= 0) & (D <= 1) & np.isin(S, [0, 1])).all():
        raise ValueError("Invalid burden, landmark rhythm or density")
    X = np.column_stack((np.ones(n), B, S, D / .1))
    singular = np.linalg.svd(X, compute_uv=False)
    tolerance = max(X.shape) * np.finfo(float).eps * singular[0]
    rank = int((singular > tolerance).sum())
    baseline = X[:, :-1]
    residual = D - baseline @ np.linalg.lstsq(baseline, D, rcond=None)[0]
    residual_sd = np.linalg.norm(residual) / np.sqrt(n-1) if n > 1 else 0.
    leverage = np.sum(np.linalg.svd(X, full_matrices=False)[0][:, :rank] ** 2, axis=1)
    spread = np.ptp(D) if n else 0
    below = int((D < .99).sum())
    counts = np.bincount(S.astype(int), minlength=2)
    centered = X[:, 1:] - X[:, 1:].mean(axis=0)
    scales = centered.std(axis=0)
    if (scales > 0).all():
        scaled = centered / scales
        scaled_rank = np.linalg.matrix_rank(np.column_stack((np.ones(n), scaled)))
        condition = np.linalg.cond(scaled)
    else:
        scaled_rank, condition = 0, np.inf
    density_variance = np.sum((D-D.mean())**2)
    residual_variance = np.sum(residual**2)
    vif = density_variance / residual_variance if residual_variance > 0 else np.inf
    checks = {
        "patients": n >= config["minimum_patients"],
        "state_counts": bool((counts >= config["minimum_per_landmark_state"]).all()),
        "rank": rank == X.shape[1] and scaled_rank == X.shape[1],
        "residual_density_sd": residual_sd >= config["minimum_residual_density_sd"],
        "density_range": spread >= config["minimum_density_range"],
        "density_below_099": below >= config["minimum_density_below_099"],
        "leverage": bool(np.isfinite(leverage).all() and np.max(leverage) < config["maximum_leverage"]),
        "residual_df": n-X.shape[1] >= config["minimum_residual_df"],
    }
    return dict(n=n, state_counts=counts.tolist(), rank=rank, scaled_rank=scaled_rank,
                residual_density_sd=residual_sd, density_range=spread,
                density_below_099=below, maximum_leverage=float(np.max(leverage)),
                vif_density=vif, scaled_condition=condition, checks=checks,
                primary_eligible=all(checks.values()),
                caution=bool(vif > 10 or np.max(leverage) > .5))
