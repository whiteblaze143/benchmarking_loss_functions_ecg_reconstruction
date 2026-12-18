"""Post-hoc supplementary HC3 draws for the nine under-supported setting-2 cells.

Uses the same generator and eligibility gate with new fixed per-cell seeds and
a count-only stopping rule. This run was not in the frozen 2,000-attempt design;
it is not counted toward SAP qualification without a dated amendment. Original
54,000-dataset results are read only and are never overwritten.
"""
from pathlib import Path
import importlib.util
import time

import numpy as np
import pandas as pd
from scipy.stats import t
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "frozen_config.yaml").read_text())
spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/02_build_blinded_manifest.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
original = pd.read_csv(ROOT / "synthetic_simulation_reconciled.csv")
cells = [(n, effect) for n in (20, 30, 39) for effect in (0, 5, -5)]
seeds = {cell: 20261251 + i for i, cell in enumerate(cells)}
rows = []
started = time.monotonic()

for n in (20, 30, 39):
    for effect in (0, 5, -5):
        o = original[(original.n == n) & (original.true_effect == effect) & (original.setting == 2)].iloc[0]
        target = max(0, 500 - int(o.valid))
        rng = np.random.default_rng(seeds[(n, effect)])
        attempts = gates_passed = valid = disagreements = fit_failures = covered = rejected = 0
        sum_error = sum_squared_error = sum_width = 0.0
        while valid < target and attempts < 100_000:
            attempts += 1
            burden = rng.uniform(.1, .9, n)
            state = rng.binomial(1, burden)
            density = np.clip(.5 + .9 * (burden - .5) + rng.normal(0, .04, n), .05, 1)
            X = np.column_stack((np.ones(n), burden, state, density / .1))
            residual_d = density - X[:, :3] @ np.linalg.lstsq(X[:, :3], density, rcond=None)[0]
            previous_gate = not (
                min(np.bincount(state, minlength=2)) < cfg["minimum_per_landmark_state"]
                or np.ptp(density) < cfg["minimum_density_range"]
                or (density < .99).sum() < cfg["minimum_density_below_099"]
                or np.linalg.norm(residual_d) / np.sqrt(n - 1) < cfg["minimum_residual_density_sd"]
                or np.linalg.matrix_rank(X) < 4)
            support = gate.feasibility(np.arange(n), burden, state, density, cfg)
            if previous_gate:
                q0, _ = np.linalg.qr(X, mode="reduced")
                previous_gate = np.max(np.sum(q0 * q0, axis=1)) < cfg["maximum_leverage"]
            disagreements += previous_gate != support["primary_eligible"]
            if not support["primary_eligible"]:
                continue
            gates_passed += 1
            q, r = np.linalg.qr(X, mode="reduced")
            hat = np.sum(q * q, axis=1)
            mu = .35 + .2 * burden + .1 * state + (effect / 10) * (density - .5)
            kappa = 4 + 8 * burden
            y = 100 * np.where(rng.random(n) < .2 + .3 * state,
                               rng.binomial(1, mu), rng.beta(mu * kappa, (1 - mu) * kappa))
            beta = np.linalg.solve(r, q.T @ y)
            resid = y - X @ beta
            influence = np.linalg.solve(r, q.T) * (resid / (1 - hat))
            se = np.linalg.norm(influence[3])
            if not np.isfinite(se) or se <= 0:
                fit_failures += 1
                continue
            half = t.ppf(1 - cfg["alpha"] / 2, n - 4) * se
            estimate = beta[3]
            covered += abs(estimate - effect) <= half
            rejected += abs(estimate) > half
            valid += 1
            sum_error += estimate - effect
            sum_squared_error += (estimate - effect) ** 2
            sum_width += 2 * half

        rows.append(dict(n=n, true_effect=effect, setting=2, seed=seeds[(n, effect)],
                         attempted=attempts, gates_passed=gates_passed,
                         valid=valid, gate_disagreements=disagreements,
                         fit_failures=fit_failures, coverage=covered / valid if valid else np.nan,
                         rejection=rejected / valid if valid else np.nan,
                         bias=sum_error / valid if valid else np.nan,
                         rmse=np.sqrt(sum_squared_error / valid) if valid else np.nan,
                         mean_ci_width=sum_width / valid if valid else np.nan,
                         target_valid=target, target_met=valid >= target,
                         attempts_cap_reached=attempts >= 100_000 and valid < target))
        print(rows[-1], flush=True)

topup = pd.DataFrame(rows)
topup.to_csv(ROOT / "synthetic_calibration_collinear_topup.csv", index=False)

combined_rows = []
for row in rows:
    o = original[(original.n == row["n"]) & (original.true_effect == row["true_effect"])
                 & (original.setting == 2)].iloc[0]
    valid = int(o.valid) + int(row["valid"])
    cov_count = round(float(o.coverage) * int(o.valid)) + int(row["coverage"] * int(row["valid"]))
    rej_count = round(float(o.rejection) * int(o.valid)) + int(row["rejection"] * int(row["valid"]))
    bias_sum = float(o.bias) * int(o.valid) + float(row["bias"]) * int(row["valid"])
    sqerr_sum = float(o.rmse) ** 2 * int(o.valid) + float(row["rmse"]) ** 2 * int(row["valid"])
    width_sum = float(o.mean_ci_width) * int(o.valid) + float(row["mean_ci_width"]) * int(row["valid"])
    coverage = cov_count / valid
    rejection = rej_count / valid
    combined_rows.append(dict(n=row["n"], true_effect=row["true_effect"], setting=2,
        original_valid=int(o.valid), topup_valid=int(row["valid"]), combined_valid=valid,
        original_attempted=int(o.attempted), topup_attempted=int(row["attempted"]),
        gate_disagreements=int(o.gate_disagreements) + int(row["gate_disagreements"]),
        bias=bias_sum / valid, rmse=np.sqrt(sqerr_sum / valid), coverage=coverage,
        coverage_mcse=np.sqrt(coverage * (1 - coverage) / valid), rejection=rejection,
        rejection_mcse=np.sqrt(rejection * (1 - rejection) / valid),
        mean_ci_width=width_sum / valid,
        support_status="supplementary_count_target_met" if valid >= 500 else "supplementary_count_target_not_met",
        calibration_status=("supplementary_rates_within_tolerance" if valid >= 500 and
            .925 <= coverage <= .975 and
            (row["true_effect"] != 0 or .025 <= rejection <= .075)
            else "supplementary_rates_outside_tolerance" if valid >= 500 else "supplementary_count_target_not_met"),
        qualification_status="not_counted_toward_original_SAP_11E_without_dated_amendment"))
combined = pd.DataFrame(combined_rows)
combined.to_csv(ROOT / "SYNTHETIC_CALIBRATION_COLLINEAR_COMBINED.csv", index=False)
print("\nCombined original + supplementary results:\n", combined.to_string(index=False), flush=True)
print("elapsed_seconds", time.monotonic() - started, flush=True)
