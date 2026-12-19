"""Patient-cluster refit bootstrap for adding Zenodo to M03 training."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (HORIZON, LOCKED_ARMS, compute_ipcw_weights,
                             eval_cal_full, fast_weighted_auroc_brier,
                             fit_model_state, predict_model_state)

LOCAL = Path("/data/mithunmanivannan/datasets/zenodo_23921320/four_cohort_extension_local")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
BOOTSTRAPS = 100
SEED = 20261221
ORIGINAL = ("IRIDIA", "LTAFDB", "SHDB")
ARMS = ("A1_Burden", "A2_Burden_Density", "A3_ConvHistory",
        "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density")


def resample_cohort(df, cohort, rng, rep):
    part = df[df.cohort == cohort]
    patients = part.patient_id.unique()
    draw = rng.choice(patients, size=len(patients), replace=True)
    copies = []
    for ix, patient in enumerate(draw):
        block = part[part.patient_id == patient].copy()
        block["_boot_patient"] = f"{cohort}:rep{rep}:draw{ix}"
        copies.append(block)
    return pd.concat(copies, ignore_index=True)


def evaluate(df_test, pred):
    times = np.maximum(df_test.remaining_sec.to_numpy(float), 1e-3)
    events = df_test.terminated.to_numpy(int)
    _, y, weights = compute_ipcw_weights(times, events, HORIZON)
    valid = weights > 0
    if valid.sum() < 5 or len(np.unique(y[valid])) < 2:
        return None
    auc, brier = fast_weighted_auroc_brier(y[valid], weights[valid], pred[valid])
    counts = df_test.groupby("_boot_patient").size()
    patient_weights = weights / df_test._boot_patient.map(counts).to_numpy(float)
    auc_patient, _ = fast_weighted_auroc_brier(y[valid], patient_weights[valid], pred[valid])
    calibration = eval_cal_full(y, weights, pred)
    return {"auroc": auc, "auroc_patient_weighted": auc_patient,
            "brier": brier, **calibration}


def main():
    df = pd.read_parquet(LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows = []
    cohorts = (*ORIGINAL, "ZENODO")
    for rep in range(BOOTSTRAPS):
        sampled = pd.concat([resample_cohort(df, cohort, rng, rep) for cohort in cohorts], ignore_index=True)
        for heldout in ORIGINAL:
            test = sampled[sampled.cohort == heldout].reset_index(drop=True)
            train_without = sampled[sampled.cohort.isin([c for c in ORIGINAL if c != heldout])].reset_index(drop=True)
            train_with = sampled[sampled.cohort != heldout].reset_index(drop=True)
            for arm in ARMS:
                for added, train in ((False, train_without), (True, train_with)):
                    try:
                        state = fit_model_state("M03_RegDiscreteLogit", train,
                                                LOCKED_ARMS[arm], seed=2026, device="cpu")
                        prediction, _ = predict_model_state(state, test)
                        metrics = evaluate(test, prediction)
                    except (ValueError, FloatingPointError):
                        metrics = None
                    if metrics is not None:
                        rows.append({"bootstrap": rep, "heldout_cohort": heldout, "arm": arm,
                                     "zenodo_added": added, **metrics})
        if (rep + 1) % 10 == 0:
            print(f"Completed patient-cluster refits: {rep+1}/{BOOTSTRAPS}", flush=True)
    samples = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    samples.to_csv(PRIVATE / "zenodo_incremental_refit_bootstrap_draws_private.csv", index=False)
    metrics = ["auroc", "auroc_patient_weighted", "brier", "cal_in_the_large_prob_diff",
               "cal_slope", "ece_10bin"]
    summaries = []
    for (heldout, arm), group in samples.groupby(["heldout_cohort", "arm"], sort=True):
        wide = group.pivot(index="bootstrap", columns="zenodo_added", values=metrics)
        for metric in metrics:
            if (metric, False) not in wide or (metric, True) not in wide:
                continue
            paired = (wide[(metric, True)] - wide[(metric, False)]).dropna().to_numpy(float)
            if not len(paired):
                continue
            summaries.append({"heldout_cohort": heldout, "arm": arm, "metric": metric,
                              "n_paired_patient_refits": len(paired),
                              "delta_with_minus_without_mean": float(np.mean(paired)),
                              "delta_ci_low": float(np.quantile(paired, .025)),
                              "delta_ci_high": float(np.quantile(paired, .975)),
                              "directional_fraction_positive": float(np.mean(paired > 0))})
    result = pd.DataFrame(summaries)
    result.to_csv(OUT / "zenodo_incremental_refit_bootstrap_summary.csv", index=False)
    print(result[result.metric.isin(["auroc", "brier", "cal_in_the_large_prob_diff"])]
          .to_string(index=False))
    print("Valid refit rows:", len(samples), "summary contrasts:", len(result))


if __name__ == "__main__":
    main()
