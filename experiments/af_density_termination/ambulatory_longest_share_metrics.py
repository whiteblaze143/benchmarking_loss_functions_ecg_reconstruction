"""Score the established longest-run-share comparator at one hour."""
import pandas as pd

from ambulatory_history_ablation import compare, tables
from external_validation import d

if __name__ == "__main__":
    base = ["burden", "log_runs", "log_recency", "longest_share"]
    models = {"history_longest": base, "history_longest_density": base + ["density"]}
    extended = []
    for _ in compare(d, "longest_share_control", models,
                     [("history_longest", "history_longest_density")], extended_rows=extended):
        pass
    pd.DataFrame(extended).to_csv(tables / "ambulatory_longest_share_extended_metrics.csv", index=False)
