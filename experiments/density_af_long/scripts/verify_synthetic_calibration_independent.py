"""Independent SVD replay of the frozen SAP 11E HC3 simulation.

Uses the frozen generator and seed, but independently implements eligibility,
OLS, HC3 standard errors, and summary aggregation. Outputs a separate check.
"""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import t
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "frozen_config.yaml").read_text())
GATE_SPEC = importlib.util.spec_from_file_location("frozen_gate", ROOT / "scripts/02_build_blinded_manifest.py")
FROZEN_GATE = importlib.util.module_from_spec(GATE_SPEC)
GATE_SPEC.loader.exec_module(FROZEN_GATE)


def eligible(burden, state, density):
    n = len(burden)
    x = np.column_stack((np.ones(n), burden, state, density / 0.1))
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    base = x[:, :3]
    ub, sb, vtb = np.linalg.svd(base, full_matrices=False)
    btol = max(base.shape) * np.finfo(float).eps * sb[0]
    brank = int(np.count_nonzero(sb > btol))
    coef = vtb[:brank].T @ ((ub[:, :brank].T @ density) / sb[:brank])
    residual_density = density - base @ coef
    centered = x[:, 1:] - x[:, 1:].mean(axis=0)
    scales = centered.std(axis=0)
    scaled_rank = 0
    if np.all(scales > 0):
        scaled = centered / scales
        scaled_full = np.column_stack((np.ones(n), scaled))
        ss = np.linalg.svd(scaled_full, compute_uv=False)
        stol = max(scaled_full.shape) * np.finfo(float).eps * ss[0]
        scaled_rank = int(np.count_nonzero(ss > stol))
    counts = np.bincount(state.astype(int), minlength=2)
    checks = (
        n >= CFG["minimum_patients"],
        bool(np.all(counts >= CFG["minimum_per_landmark_state"])),
        rank == 4 and scaled_rank == 4,
        np.linalg.norm(residual_density) / np.sqrt(n - 1) >= CFG["minimum_residual_density_sd"],
        np.ptp(density) >= CFG["minimum_density_range"],
        int((density < 0.99).sum()) >= CFG["minimum_density_below_099"],
        np.max(np.sum(u[:, :rank] ** 2, axis=1)) < CFG["maximum_leverage"],
        n - 4 >= CFG["minimum_residual_df"],
    )
    return all(checks), x


def hc3_svd(x, y):
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    pinv = (vt.T / singular) @ u.T
    beta = pinv @ y
    residual = y - x @ beta
    leverage = np.sum(u**2, axis=1)
    influence = pinv * (residual / (1 - leverage))
    return beta, float(np.linalg.norm(influence[3]))


rng = np.random.default_rng(CFG["simulation_seed"])
settings = [(0.2, 0.18, 0), (0.9, 0.04, 0), (0.4, 0.12, 0.35)]
rows = []
for n in (20, 30, 39):
    for effect in (0, 5, -5):
        for setting, (c, spread, atom) in enumerate(settings, 1):
            estimates, covers, rejects, widths = [], [], [], []
            accepted = 0
            gate_disagreements = 0
            for _ in range(CFG["simulation_replicates"]):
                burden = rng.uniform(0.1, 0.9, n)
                state = rng.binomial(1, burden)
                density = np.clip(0.5 + c * (burden - 0.5) + rng.normal(0, spread, n), 0.05, 1)
                density[rng.random(n) < atom] = 1
                ok, x = eligible(burden, state, density)
                reference_ok = FROZEN_GATE.feasibility(np.arange(n), burden, state, density, CFG)["primary_eligible"]
                gate_disagreements += (ok != reference_ok)
                if not ok:
                    continue
                accepted += 1
                mu = 0.35 + 0.2 * burden + 0.1 * state + (effect / 10) * (density - 0.5)
                kappa = 4 + 8 * burden
                y_beta = rng.beta(mu * kappa, (1 - mu) * kappa)
                y_binary = rng.binomial(1, mu)
                y = 100 * np.where(rng.random(n) < 0.2 + 0.3 * state, y_binary, y_beta)
                beta, se = hc3_svd(x, y)
                if not np.isfinite(se) or se <= 0:
                    continue
                half = t.ppf(1 - CFG["alpha"] / 2, n - 4) * se
                estimates.append(beta[3])
                covers.append(abs(beta[3] - effect) <= half)
                rejects.append(abs(beta[3]) > half)
                widths.append(2 * half)
            count = len(estimates)
            arr = np.asarray(estimates)
            cover_rate = float(np.mean(covers)) if count else np.nan
            reject_rate = float(np.mean(rejects)) if count else np.nan
            rows.append(dict(n=n, true_effect=effect, setting=setting,
                attempted=CFG["simulation_replicates"], gates_passed=accepted, valid=count,
                gate_disagreements=gate_disagreements,
                bias=float(np.mean(arr - effect)) if count else np.nan,
                rmse=float(np.sqrt(np.mean((arr-effect)**2))) if count else np.nan,
                coverage=cover_rate,
                coverage_mcse=float(np.sqrt(cover_rate*(1-cover_rate)/count)) if count else np.nan,
                rejection=reject_rate,
                rejection_mcse=float(np.sqrt(reject_rate*(1-reject_rate)/count)) if count else np.nan,
                mean_ci_width=float(np.mean(widths)) if count else np.nan))
            print(n, effect, setting, "accepted", accepted, "valid", count, flush=True)

pd.DataFrame(rows).to_csv(ROOT / "synthetic_calibration_independent_check.csv", index=False)
