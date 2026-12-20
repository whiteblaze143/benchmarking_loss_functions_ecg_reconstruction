"""Compare conventional history with the same model plus prior outcomes."""
import argparse
from pathlib import Path

import pandas as pd

from run_real_data_audit import _patient_bootstrap_draws, _patient_cluster_bootstrap_delta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--subset", default="ALL_EPISODES")
    parser.add_argument("--clock", choices=["clockA", "clockB"], default="clockB")
    parser.add_argument("--hours", type=int, default=1)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    tag = f"{args.subset}_{args.clock}_{args.hours}h"
    predictions = pd.read_parquet(args.directory / f"exp4_loco_predictions_{tag}.parquet")
    metrics = pd.read_csv(args.directory / f"exp4_loco_metrics_{tag}.csv")
    horizon = args.hours * 3600 - (360 if args.clock == "clockA" else 0)
    cohorts = ["IRIDIA-AF", "SHDB-AF", "LTAFDB"]
    scopes = {c: predictions[predictions.cohort == c].reset_index(drop=True) for c in cohorts}
    scopes["POOLED"] = predictions.reset_index(drop=True)
    draws = {c: _patient_bootstrap_draws(df, horizon, args.n_boot) for c, df in scopes.items()}
    scopes["MACRO"] = scopes["POOLED"]
    draws["MACRO"] = draws["POOLED"]
    base, new = "M3_conventional_history", "M4_history_plus_causal_counts"
    rows = []
    for family in ["lr", "cox"]:
        for scope, frame in scopes.items():
            a = metrics[(metrics.family == family) & (metrics.scope == scope) & (metrics.model == base)].iloc[0]
            b = metrics[(metrics.family == family) & (metrics.scope == scope) & (metrics.model == new)].iloc[0]
            interval = _patient_cluster_bootstrap_delta(
                frame, f"prob_{family}_{base}", f"prob_{family}_{new}",
                "y_ipcw", "w_ipcw", horizon, n_boot=args.n_boot,
                draws=draws[scope], macro=scope == "MACRO",
            )
            rows.append({"family": family, "scope": scope, "base_model": base, "new_model": new,
                         "auroc_base": a.ipcw_auroc, "auroc_new": b.ipcw_auroc,
                         "delta_auroc": b.ipcw_auroc - a.ipcw_auroc,
                         "brier_base": a.ipcw_brier, "brier_new": b.ipcw_brier,
                         "delta_brier": b.ipcw_brier - a.ipcw_brier, **interval})
    pd.DataFrame(rows).to_csv(args.directory / f"history_increment_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
