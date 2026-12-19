"""Pair existing original-cohort test metrics for training with/without Zenodo."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/af_termination_four_cohort_extension/results/cohort_permutations/cross_cohort_prediction_results.csv"
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
ORIGINAL = ("IRIDIA", "LTAFDB", "SHDB")
METRICS = ("auroc", "auroc_patient_weighted", "brier", "mean_obs_60m",
           "mean_pred_60m", "cal_in_the_large_prob_diff", "cal_slope", "ece_10bin")


def main():
    frame = pd.read_csv(SOURCE)
    rows = []
    for heldout in ORIGINAL:
        train_without = "+".join(c for c in ORIGINAL if c != heldout)
        train_with = "+".join(c for c in ORIGINAL if c != heldout) + "+ZENODO"
        base = frame[(frame.test_subset == heldout) & (frame.train_subset == train_without)]
        augmented = frame[(frame.test_subset == heldout) & (frame.train_subset == train_with)]
        keys = ["model", "arm"]
        paired = base.merge(augmented, on=keys, suffixes=("_without_zenodo", "_with_zenodo"),
                            validate="one_to_one")
        if paired.empty:
            raise RuntimeError(f"No matched metric pairs for held-out cohort {heldout}")
        for row in paired.itertuples(index=False):
            record = {"heldout_cohort": heldout, "model": row.model, "arm": row.arm,
                      "n_test_episodes": int(row.n_test_episodes_without_zenodo),
                      "n_test_patients": int(row.n_test_patients_without_zenodo),
                      "same_test_denominators": bool(
                          row.n_test_episodes_without_zenodo == row.n_test_episodes_with_zenodo and
                          row.n_test_patients_without_zenodo == row.n_test_patients_with_zenodo),
                      "training_without_zenodo": train_without,
                      "training_with_zenodo": train_with,
                      "n_train_episodes_without_zenodo": int(row.n_train_episodes_without_zenodo),
                      "n_train_episodes_with_zenodo": int(row.n_train_episodes_with_zenodo)}
            for metric in METRICS:
                a = getattr(row, f"{metric}_without_zenodo")
                b = getattr(row, f"{metric}_with_zenodo")
                record[f"{metric}_without_zenodo"] = a
                record[f"{metric}_with_zenodo"] = b
                record[f"delta_{metric}_with_minus_without"] = b - a
            rows.append(record)
    result = pd.DataFrame(rows)
    if not result.same_test_denominators.all():
        raise RuntimeError("Matched training comparisons do not share the held-out denominator")
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "zenodo_incremental_existing_matched_metrics.csv", index=False)
    primary = result[result.model == "M03_RegDiscreteLogit"]
    print("Matched rows:", len(result), "all same held-out denominators:", result.same_test_denominators.all())
    print("M03 RegDiscreteLogit:")
    print(primary[["heldout_cohort", "arm", "n_test_patients", "delta_auroc_with_minus_without",
                   "delta_auroc_patient_weighted_with_minus_without", "delta_brier_with_minus_without",
                   "delta_cal_in_the_large_prob_diff_with_minus_without"]].to_string(index=False))


if __name__ == "__main__":
    main()
