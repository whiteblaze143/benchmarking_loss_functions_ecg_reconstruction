"""Patient-resampled refit of sustained-endpoint logistic LOCO comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_real_data_audit import _ipcw_by_cohort
from af_audit.metrics import weighted_auroc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    data = pd.read_parquet(args.predictions)
    data["density_zero_filled"] = data.density.fillna(0)
    data["has_prior_res"] = (data.n_prior_resolved_clockB > 0).astype(float)
    base = ["burden", "prior_af_present", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"]
    history = base + ["n_prior_term_clockB", "n_prior_nonterm_clockB", "prior_term_rate_shrunk_clockB", "has_prior_res"]
    arms = {"history": base, "outcomes": history, "density": history + ["density_zero_filled"]}
    groups = {c: [g for _, g in part.groupby("patient_id", sort=True)] for c, part in data.groupby("cohort", sort=True)}
    rng = np.random.default_rng(args.seed)
    results, failures = [], []
    for rep in range(args.replicates):
        sample = pd.concat([parts[i] for parts in groups.values() for i in rng.integers(len(parts), size=len(parts))], ignore_index=True)
        scores = {name: [] for name in arms}
        try:
            for cohort in groups:
                train = sample[sample.cohort != cohort].copy()
                test = sample[sample.cohort == cohort].copy()
                ytr, wtr = _ipcw_by_cohort(train, 3600.)
                yte, wte = _ipcw_by_cohort(test, 3600.)
                train_known, test_known = wtr > 0, wte > 0
                for name, features in arms.items():
                    model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(C=.5, max_iter=2000))])
                    model.fit(train.loc[train_known, features], ytr[train_known].astype(int), logit__sample_weight=wtr[train_known])
                    prob = model.predict_proba(test[features])[:, 1]
                    auc = weighted_auroc(yte, prob, wte)
                    if not np.isfinite(auc):
                        raise ValueError(f"undefined AUROC in {cohort}")
                    brier = float(np.sum(wte[test_known]*(yte[test_known]-prob[test_known])**2)/len(test))
                    scores[name].append((auc, brier))
            mean = {name: np.mean(values, axis=0) for name, values in scores.items()}
            for new, old in [("outcomes", "history"), ("density", "outcomes")]:
                results.append({"replicate": rep, "contrast": f"{new}_minus_{old}", "delta_auc": mean[new][0]-mean[old][0], "delta_brier": mean[new][1]-mean[old][1]})
        except Exception as exc:
            failures.append({"replicate": rep, "error": f"{type(exc).__name__}: {exc}"})
        if (rep+1) % 100 == 0:
            print(f"{rep+1}/{args.replicates}, valid {rep+1-len(failures)}", flush=True)
    result = pd.DataFrame(results)
    result.to_csv(args.output / "FULL_REFIT_BOOTSTRAP_DRAWS.csv", index=False)
    pd.DataFrame(failures, columns=["replicate", "error"]).to_csv(args.output / "FULL_REFIT_BOOTSTRAP_FAILURES.csv", index=False)
    summary = []
    for contrast, group in result.groupby("contrast"):
        row = {"contrast": contrast, "requested": args.replicates, "valid": len(group), "failed": len(failures), "seed": args.seed}
        for metric in ["delta_auc", "delta_brier"]:
            row[metric+"_mean"] = group[metric].mean()
            row[metric+"_low"], row[metric+"_high"] = group[metric].quantile([.025, .975])
        summary.append(row)
    pd.DataFrame(summary).to_csv(args.output / "FULL_REFIT_BOOTSTRAP_SUMMARY.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
