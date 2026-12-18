"""Difference-in-differences for density-specific gains from adding Zenodo."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
INPUT = PRIVATE / "zenodo_incremental_refit_bootstrap_draws_private.csv"


def main():
    draws = pd.read_csv(INPUT)
    selected = draws[
        draws.arm.isin(["A3_ConvHistory", "A4_ConvHistory_Density"])
    ].copy()
    key = ["heldout_cohort", "bootstrap"]
    values = selected.pivot(index=key, columns=["arm", "zenodo_added"], values="auroc")
    required = [("A3_ConvHistory", False), ("A4_ConvHistory_Density", False),
                ("A3_ConvHistory", True), ("A4_ConvHistory_Density", True)]
    absent = [column for column in required if column not in values.columns]
    if absent:
        raise ValueError(f"Missing required paired arms/conditions: {absent}")
    paired = values[required].dropna().copy()
    paired["density_gain_without_zenodo"] = (
        paired[("A4_ConvHistory_Density", False)] - paired[("A3_ConvHistory", False)])
    paired["density_gain_with_zenodo"] = (
        paired[("A4_ConvHistory_Density", True)] - paired[("A3_ConvHistory", True)])
    paired["density_specific_zenodo_interaction"] = (
        paired["density_gain_with_zenodo"] - paired["density_gain_without_zenodo"])
    rows = []
    for cohort, group in paired.groupby(level="heldout_cohort", sort=True):
        row = {"heldout_cohort": cohort, "n_complete_paired_refits": len(group)}
        for column, label in (
            ("density_gain_without_zenodo", "density_gain_without_zenodo"),
            ("density_gain_with_zenodo", "density_gain_with_zenodo"),
            ("density_specific_zenodo_interaction", "density_specific_zenodo_interaction"),
        ):
            sample = group[column].to_numpy(float)
            row[f"{label}_mean"] = float(np.mean(sample))
            row[f"{label}_ci_low"] = float(np.quantile(sample, .025))
            row[f"{label}_ci_high"] = float(np.quantile(sample, .975))
        rows.append(row)
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "zenodo_density_specific_increment_did_v1.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
