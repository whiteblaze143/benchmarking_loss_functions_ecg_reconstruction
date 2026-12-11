"""Restricted wild-bootstrap null calibration on hypothetical patient data."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "frozen_config.yaml").read_text())
rng = np.random.default_rng(config["simulation_seed"])
rows = []
start = time.monotonic()
for n in (20, 39):
    for setting, c, sd, atom in ((1, .2, .18, 0), (3, .4, .12, .35)):
        passed, valid, rejected, failures = 0, 0, 0, 0
        for _ in range(config["wild_calibration_replicates"]):
            B = rng.uniform(.1, .9, n)
            S = rng.binomial(1, B)
            D = np.clip(.5 + c * (B - .5) + rng.normal(0, sd, n), .05, 1)
            D[rng.random(n) < atom] = 1
            X = np.column_stack((np.ones(n), B, S, D / .1))
            residual = D - X[:, :3] @ np.linalg.lstsq(X[:, :3], D, rcond=None)[0]
            if (np.min(np.bincount(S, minlength=2)) < config["minimum_per_landmark_state"]
                    or np.ptp(D) < config["minimum_density_range"]
                    or (D < .99).sum() < config["minimum_density_below_099"]
                    or np.linalg.norm(residual) / np.sqrt(n - 1) < config["minimum_residual_density_sd"]
                    or np.linalg.matrix_rank(X) < 4):
                continue
            q, r = np.linalg.qr(X, mode="reduced")
            h = np.sum(q*q, axis=1)
            if np.max(h) >= config["maximum_leverage"]:
                continue
            passed += 1
            mu = .35 + .2 * B + .1 * S
            kappa = 4 + 8 * B
            y = 100 * np.where(rng.random(n) < .2 + .3 * S,
                               rng.binomial(1, mu), rng.beta(mu*kappa, (1-mu)*kappa))
            operator = np.linalg.solve(r, q.T)
            beta = operator @ y
            residuals = y - X @ beta
            observed_se = np.linalg.norm(operator[-1] * residuals / (1-h))
            restricted_q, _ = np.linalg.qr(X[:, :-1], mode="reduced")
            restricted_h = np.sum(restricted_q * restricted_q, axis=1)
            fitted = restricted_q @ (restricted_q.T @ y)
            scaled = (y - fitted) / (1 - restricted_h)
            signs = rng.choice([-1., 1.], (n, config["wild_calibration_draws"]))
            samples = fitted[:, None] + scaled[:, None] * signs
            b = operator @ samples
            error = samples - X @ b
            se = np.sqrt(np.sum((operator[-1, :, None] * error / (1-h[:, None]))**2, axis=0))
            ok = np.isfinite(se) & (se > 0)
            if not np.isfinite(observed_se) or observed_se <= 0 or 1-ok.mean() > .01:
                failures += 1
                continue
            p = (1 + np.count_nonzero(abs(b[-1, ok] / se[ok]) >= abs(beta[-1] / observed_se))) / (1 + ok.sum())
            valid += 1
            rejected += p < config["alpha"]
        rate = rejected / valid if valid else np.nan
        rows.append(dict(n=n, setting=setting, attempted=config["wild_calibration_replicates"],
                         gates_passed=passed, valid=valid, failed=failures, rejected=rejected,
                         rejection_rate=rate, mcse=np.sqrt(rate*(1-rate)/valid) if valid else np.nan,
                         bootstrap_draws=config["wild_calibration_draws"]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(root / "synthetic_wild_calibration_results.csv", index=False)
print("elapsed_seconds", time.monotonic()-start)
