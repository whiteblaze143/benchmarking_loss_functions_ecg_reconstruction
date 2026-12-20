"""Summarize feature dependence in the frozen canonical episode table."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = pd.read_parquet(args.manifest)
    assert (d.f4_n_prior_resolved_60m == d.f4_n_prior_term_60m+d.f4_n_prior_nonterm_60m).all()
    fields = ["w6h_burden", "w6h_density", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]
    rows, vif_rows, rank_rows = [], [], []
    for scope, sample in [("density_defined", d[d.w6h_density.notna()]), ("all_eligible", d)]:
        complete = sample[fields].dropna()
        for method in ["pearson", "spearman"]:
            corr = complete.corr(method=method)
            for i, left in enumerate(fields):
                for right in fields[i+1:]:
                    rows.append({"scope": scope, "method": method, "feature_a": left, "feature_b": right,
                                 "correlation": corr.loc[left, right], "episodes": len(complete)})
        # Density is structurally undefined for some all-eligible episodes.
        # VIF therefore uses the density-defined complete cases for both scopes.
        x = complete[fields].to_numpy(float)
        scale = x.std(axis=0)
        if np.any(scale <= 1e-12):
            raise ValueError(f"constant feature in {scope}")
        design = np.column_stack([np.ones(len(x)), (x-x.mean(axis=0))/scale])
        for i, feature in enumerate(fields):
            vif_rows.append({"scope": scope, "feature": feature, "vif": variance_inflation_factor(design, i+1),
                             "episodes": len(complete), "patients": sample.loc[complete.index, "patient"].nunique()})
        s = np.linalg.svd(design, compute_uv=False)
        rank_rows.append({"scope": scope, "design": "density history with two component counts", "episodes": len(complete),
                          "columns_with_intercept": design.shape[1], "rank": np.linalg.matrix_rank(design),
                          "condition_number": s[0]/s[-1]})
    counts = d[["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]].to_numpy(float)
    count_design = np.column_stack([np.ones(len(counts)), counts])
    rank_rows.append({"scope": "all_eligible", "design": "resolved count and both component counts", "episodes": len(d),
                      "columns_with_intercept": count_design.shape[1], "rank": np.linalg.matrix_rank(count_design),
                      "condition_number": np.inf})
    pd.DataFrame(rows).to_csv(args.output / "FEATURE_CORRELATIONS.csv", index=False)
    pd.DataFrame(vif_rows).to_csv(args.output / "FEATURE_VIF.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(args.output / "FEATURE_DESIGN_RANK.csv", index=False)
    print(pd.DataFrame(vif_rows).query("scope == 'density_defined'").to_string(index=False))
    print(pd.DataFrame(rank_rows).to_string(index=False))


if __name__ == "__main__":
    main()
