"""SAP section 11E synthetic regression calibration, no patient data."""
from pathlib import Path
import time
import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import t
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "frozen_config.yaml").read_text())
spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/02_build_blinded_manifest.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
rng = np.random.default_rng(cfg["simulation_seed"])
settings = [(0.2, 0.18, 0), (0.9, 0.04, 0), (0.4, 0.12, 0.35)]
rows = []
start = time.monotonic()
for n in (20, 30, 39):
    for effect in (0, 5, -5):
        for setting, (c, s, atom) in enumerate(settings, 1):
            estimates, cover, rejection, widths, accepted, disagreements = [], [], [], [], 0, 0
            for _ in range(cfg["simulation_replicates"]):
                burden = rng.uniform(.1, .9, n)
                state = rng.binomial(1, burden)
                density = np.clip(.5 + c * (burden - .5) + rng.normal(0, s, n), .05, 1)
                density[rng.random(n) < atom] = 1
                X = np.column_stack((np.ones(n), burden, state, density / .1))
                residual_d = density - X[:, :3] @ np.linalg.lstsq(X[:, :3], density, rcond=None)[0]
                previous_gate = not (
                    min(np.bincount(state, minlength=2)) < cfg["minimum_per_landmark_state"]
                    or np.ptp(density) < cfg["minimum_density_range"]
                    or (density < .99).sum() < cfg["minimum_density_below_099"]
                    or np.linalg.norm(residual_d) / np.sqrt(n - 1) < cfg["minimum_residual_density_sd"]
                    or np.linalg.matrix_rank(X) < 4)
                design_support = gate.feasibility(np.arange(n), burden, state, density, cfg)
                if previous_gate:
                    q_prev, _ = np.linalg.qr(X, mode="reduced")
                    previous_gate = max(np.sum(q_prev*q_prev, axis=1)) < cfg["maximum_leverage"]
                disagreements += previous_gate != design_support["primary_eligible"]
                if not design_support["primary_eligible"]:
                    continue
                q, r = np.linalg.qr(X, mode="reduced")
                hat = np.sum(q * q, axis=1)
                accepted += 1
                mu = .35 + .2 * burden + .1 * state + (effect / 10) * (density - .5)
                kappa = 4 + 8 * burden
                y_beta = rng.beta(mu * kappa, (1 - mu) * kappa)
                y_binary = rng.binomial(1, mu)
                y = 100 * np.where(rng.random(n) < .2 + .3 * state, y_binary, y_beta)
                beta = np.linalg.solve(r, q.T @ y)
                resid = y - X @ beta
                influence = np.linalg.solve(r, q.T) * (resid / (1 - hat))
                se = np.linalg.norm(influence[3])
                if not np.isfinite(se) or se <= 0:
                    continue
                half = t.ppf(1 - cfg["alpha"] / 2, n - 4) * se
                estimates.append(beta[3]); cover.append(abs(beta[3] - effect) <= half)
                rejection.append(abs(beta[3]) > half); widths.append(2 * half)
            count = len(estimates)
            rows.append(dict(n=n, true_effect=effect, setting=setting,
                attempted=cfg["simulation_replicates"], gates_passed=accepted, valid=count, gate_disagreements=disagreements,
                bias=np.mean(np.array(estimates)-effect) if count else np.nan,
                rmse=np.sqrt(np.mean((np.array(estimates)-effect)**2)) if count else np.nan,
                coverage=np.mean(cover) if count else np.nan,
                coverage_mcse=np.sqrt(np.mean(cover)*(1-np.mean(cover))/count) if count else np.nan,
                rejection=np.mean(rejection) if count else np.nan,
                rejection_mcse=np.sqrt(np.mean(rejection)*(1-np.mean(rejection))/count) if count else np.nan,
                mean_ci_width=np.mean(widths) if count else np.nan))
            print(n, effect, setting, "accepted", accepted, "valid", count, flush=True)
pd.DataFrame(rows).to_csv(ROOT / "synthetic_simulation_reconciled.csv", index=False)
print("elapsed seconds", time.monotonic()-start, flush=True)
