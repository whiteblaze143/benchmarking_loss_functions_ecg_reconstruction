"""Outcome-blind feasibility for fixed 0-48 h / 48-96 h Zenodo windows.

This is an exploratory extension using the previously audited provisional map.
It reports only aggregate eligibility/support counts; patient rows stay local.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
sys.path.insert(0, str(ROOT / "experiments/af_density_longitudinal_phenotype"))
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("reliability", ROOT / "experiments/af_density_longitudinal_phenotype/01_zenodo_reliability_convergence.py")
reliability = module_from_spec(spec)
spec.loader.exec_module(reliability)

WINDOW = 48 * 3600.0
REGIMES = (("strict_complete", "strict"),
           ("95pct_unknown_as_nonAF", "unknown_as_nonAF"),
           ("95pct_unknown_as_AF", "unknown_as_AF"))


def coverage_only(g, start, duration):
    end = start + duration
    unknown_s = 0.0
    for row in g.itertuples(index=False):
        if row.rhythm != "unknown":
            continue
        unknown_s += max(0.0, min(end, float(row.end_sec)) - max(start, float(row.start_sec)))
    return max(0.0, min(1.0, 1.0 - unknown_s / duration))


def main():
    people, _ = reliability.load_timelines()
    rows = []
    summaries = []
    for patient, (g, record_duration) in people.items():
        if record_duration < 2 * WINDOW:
            for regime, _ in REGIMES:
                rows.append({"patient": patient, "regime": regime, "eligible": False,
                             "reason": "record_shorter_than_96h"})
            continue

        landmark = g[(g.start_sec < WINDOW) & (g.end_sec >= WINDOW)].tail(1)
        landmark_state = landmark.rhythm.iloc[0] if len(landmark) else "unknown"
        for regime, fill in REGIMES:
            h_cov, h_burden, h_density = reliability.get_window(g, 0.0, WINDOW, fill)
            f_cov = coverage_only(g, WINDOW, WINDOW)
            if regime == "strict_complete":
                h_ok = h_cov >= 1 - 1e-10
                f_ok = f_cov >= 1 - 1e-10
            else:
                h_ok = h_cov >= .95 - 1e-10
                f_ok = f_cov >= .95 - 1e-10
            model_landmark = landmark_state
            if model_landmark == "unknown" and fill == "unknown_as_AF":
                model_landmark = "AF"
            elif model_landmark == "unknown" and fill == "unknown_as_nonAF":
                model_landmark = "nonAF"
            eligible = bool(h_ok and f_ok and np.isfinite(h_density)
                            and np.isfinite(h_burden) and 0 < h_burden < 1
                            and model_landmark in ("AF", "nonAF"))
            reason = "eligible" if eligible else ";".join(
                x for x, bad in (
                    ("history_coverage", not h_ok),
                    ("future_coverage", not f_ok),
                    ("history_density_undefined", not np.isfinite(h_density)),
                    ("history_burden_boundary", not (np.isfinite(h_burden) and 0 < h_burden < 1)),
                    ("landmark_unknown", model_landmark not in ("AF", "nonAF")),
                ) if bad)
            rows.append({"patient": patient, "regime": regime, "eligible": eligible,
                         "reason": reason, "history_coverage": h_cov,
                         "future_coverage": f_cov, "burden": h_burden,
                         "density": h_density, "landmark_state": model_landmark,
                         "history_coverage_pass": h_ok, "future_coverage_pass": f_ok,
                         "density_defined": bool(np.isfinite(h_density)),
                         "partial_burden": bool(np.isfinite(h_burden) and 0 < h_burden < 1),
                         "landmark_known": model_landmark in ("AF", "nonAF")})

    private = pd.DataFrame(rows)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    private.to_parquet(PRIVATE / "future_window_feasibility_private.parquet", index=False)
    for regime, _ in REGIMES:
        x = private[private.regime == regime]
        e = x[x.eligible]
        counts = {"regime": regime, "n_records": len(x), "n_eligible": len(e),
                  "n_history_coverage_pass": int(x.history_coverage_pass.sum()),
                  "n_future_coverage_pass": int(x.future_coverage_pass.sum()),
                  "n_density_defined": int(x.density_defined.sum()),
                  "n_partial_history_burden": int(x.partial_burden.sum()),
                  "n_landmark_known": int(x.landmark_known.sum()),
                  "n_landmark_AF": int((e.landmark_state == "AF").sum()),
                  "n_landmark_nonAF": int((e.landmark_state == "nonAF").sum())}
        if len(e):
            b = e.burden.to_numpy(float)
            d = e.density.to_numpy(float)
            s = (e.landmark_state == "AF").to_numpy(float)
            X = np.column_stack([np.ones(len(e)), b, s, d / .1])
            rank = int(np.linalg.matrix_rank(X))
            residual_d = d - np.linalg.lstsq(np.column_stack([np.ones(len(e)), b, s]), d, rcond=None)[0] @ np.column_stack([np.ones(len(e)), b, s]).T
            counts.update({"design_rank": rank, "design_columns": 4,
                           "density_range": float(np.ptp(d)),
                           "density_resid_sd": float(np.sqrt(np.square(residual_d).sum() / max(1, len(e) - 1))),
                           "n_density_below_0_99": int((d < .99).sum()),
                           "n_landmark_AF_in_eligible": int((e.landmark_state == "AF").sum()),
                           "n_landmark_nonAF_in_eligible": int((e.landmark_state == "nonAF").sum())})
        summaries.append(counts)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(OUT / "zenodo_future_window_feasibility.csv", index=False)
    print(pd.DataFrame(summaries).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
