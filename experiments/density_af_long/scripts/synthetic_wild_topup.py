"""Stage A task 8: fixed top-up of 50 additional attempted datasets per n=20 wild-bootstrap cell.

Predetermined independent seeds (setting 1: 20261301, setting 3: 20261302). Same generator, gates and
999-draw restricted wild bootstrap as synthetic_wild_calibration.py. Reports original, top-up and
combined counts including all gate rejections and failures. No stopping rule based on rejection rate.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "frozen_config.yaml").read_text())
ATTEMPTS = 50
SEEDS = {1: 20261301, 3: 20261302}
SETTINGS = {1: (.2, .18, 0), 3: (.4, .12, .35)}
n = 20
original = pd.read_csv(root / "synthetic_wild_calibration_results.csv")
rows = []
for setting, (c, sd, atom) in SETTINGS.items():
    rng = np.random.default_rng(SEEDS[setting])
    passed = valid = rejected = failures = 0
    for _ in range(ATTEMPTS):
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
        h = np.sum(q * q, axis=1)
        if np.max(h) >= config["maximum_leverage"]:
            continue
        passed += 1
        mu = .35 + .2 * B + .1 * S
        kappa = 4 + 8 * B
        y = 100 * np.where(rng.random(n) < .2 + .3 * S, rng.binomial(1, mu), rng.beta(mu * kappa, (1 - mu) * kappa))
        operator = np.linalg.solve(r, q.T)
        beta = operator @ y
        observed_se = np.linalg.norm(operator[-1] * (y - X @ beta) / (1 - h))
        rq, _ = np.linalg.qr(X[:, :-1], mode="reduced")
        rh = np.sum(rq * rq, axis=1)
        fitted = rq @ (rq.T @ y)
        scaled = (y - fitted) / (1 - rh)
        signs = rng.choice([-1., 1.], (n, config["wild_calibration_draws"]))
        samples = fitted[:, None] + scaled[:, None] * signs
        b = operator @ samples
        error = samples - X @ b
        se = np.sqrt(np.sum((operator[-1, :, None] * error / (1 - h[:, None])) ** 2, axis=0))
        ok = np.isfinite(se) & (se > 0)
        if not np.isfinite(observed_se) or observed_se <= 0 or 1 - ok.mean() > .01:
            failures += 1
            continue
        p = (1 + np.count_nonzero(abs(b[-1, ok] / se[ok]) >= abs(beta[-1] / observed_se))) / (1 + ok.sum())
        valid += 1
        rejected += p < config["alpha"]
    rows.append(dict(source="topup", n=n, setting=setting, seed=SEEDS[setting], attempted=ATTEMPTS,
                     gate_rejected=ATTEMPTS - passed, gates_passed=passed, valid=valid, failed=failures, rejected=rejected))
    o = original[(original.n == n) & (original.setting == setting)].iloc[0]
    rows.append(dict(source="original", n=n, setting=setting, seed=config["simulation_seed"], attempted=int(o.attempted),
                     gate_rejected=int(o.attempted - o.gates_passed), gates_passed=int(o.gates_passed),
                     valid=int(o.valid), failed=int(o.failed), rejected=int(o.rejected)))
    t = rows[-2]
    rows.append(dict(source="combined", n=n, setting=setting, seed="", attempted=t["attempted"] + int(o.attempted),
                     gate_rejected=t["gate_rejected"] + int(o.attempted - o.gates_passed),
                     gates_passed=t["gates_passed"] + int(o.gates_passed), valid=t["valid"] + int(o.valid),
                     failed=t["failed"] + int(o.failed), rejected=t["rejected"] + int(o.rejected)))
out = pd.DataFrame(rows)
out["rejection_rate"] = out["rejected"] / out["valid"]
out["mcse"] = np.sqrt(out["rejection_rate"] * (1 - out["rejection_rate"]) / out["valid"])
out["bootstrap_draws"] = config["wild_calibration_draws"]
out.to_csv(root / "synthetic_wild_topup_results.csv", index=False)
print(out.to_string(index=False))
