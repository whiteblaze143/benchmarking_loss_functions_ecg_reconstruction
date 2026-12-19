"""Recompute clustered within-minus-between uncertainty on parent matched samples."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from clustered_cox import cluster_covariance
from replay_predictive_uncertainty import parent


def refit_difference(sample, penalty):
    fit = parent.fit_cox(sample, ["within", "between", "burden"],
                         strata_col="cohort", pen=penalty)
    if fit is None or not {"within", "between"} <= set(fit[2]):
        return np.nan
    params = fit[0].params_
    return float(params["within"] - params["between"])


def bootstrap_difference(sample, penalty, repetitions=399):
    rng = np.random.default_rng(2026)
    groups = [[group for _, group in stratum.groupby("patient_id")]
              for _, stratum in sample.groupby("cohort")]
    draws = []
    for _ in range(repetitions):
        selected = [group[index] for group in groups
                    for index in rng.integers(len(group), size=len(group))]
        resample = pd.concat([group.assign(patient_id=f"draw_{i}")
                              for i, group in enumerate(selected)], ignore_index=True)
        draws.append(refit_difference(resample, penalty))
    valid = np.asarray(draws)[np.isfinite(draws)]
    interval = np.quantile(valid, [0.025, 0.975]) if len(valid) >= 0.9 * repetitions else [np.nan, np.nan]
    leave_out = np.array([refit_difference(sample.drop(index=group.index), penalty)
                          for _, group in sample.groupby(["cohort", "patient_id"])])
    return dict(bootstrap_lower=interval[0], bootstrap_upper=interval[1],
                bootstrap_valid=len(valid), bootstrap_invalid=repetitions - len(valid),
                leave_patient_out_min=np.nanmin(leave_out), leave_patient_out_max=np.nanmax(leave_out),
                leave_patient_out_valid=int(np.isfinite(leave_out).sum()))


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data["T"] = data.remaining_sec.clip(lower=1e-3)
    data["E"] = data.terminated.astype(int)
    frozen = pd.read_csv(Path(parent.RES) / "matched_window_cox_associations.csv")
    frozen = frozen.set_index(["coverage_regime", "comparison", "window_evaluated", "model"])
    rows = []
    for hours in (24, 48):
        for limit, prefix in [(0.0, "density_strict100"), (0.05, "density_unk_as_nonaf")]:
            short, long = f"{prefix}_6h", f"{prefix}_{hours}h"
            eligible = (data.has_len_6h & data[f"has_len_{hours}h"]
                        & (data.unk_frac_6h <= limit + 1e-9)
                        & (data[f"unk_frac_{hours}h"] <= limit + 1e-9))
            pair = data.loc[eligible].dropna(subset=[short, long]).copy()
            for window, density in [(6, short), (hours, long)]:
                pair["between"] = pair.groupby("patient_id")[density].transform("mean") / 0.1
                pair["within"] = pair[density] / 0.1 - pair["between"]
                pair["burden"] = pair[f"burden_full_{window}h"] / 0.1
                for penalty in (0.0001, 0.01):
                    fit = parent.fit_cox(pair, ["within", "between", "burden"],
                                         strata_col="cohort", pen=penalty)
                    if fit is None:
                        raise RuntimeError(f"Fit failed for {hours}h, {window}h, {limit}, {penalty}")
                    model, sample, names = fit
                    x = sample[names].to_numpy()
                    beta = model.params_.loc[names].to_numpy()
                    bread = model.variance_matrix_.loc[names, names].to_numpy()
                    cluster = (sample.cohort + ":" + sample.patient_id.astype(str)).to_numpy()
                    covariance = cluster_covariance(
                        x, sample["T"].to_numpy(), sample["E"].to_numpy(bool),
                        sample.cohort.to_numpy(), cluster, beta, bread,
                    )
                    contrast = np.zeros(len(names))
                    contrast[names.index("within")] = 1
                    contrast[names.index("between")] = -1
                    difference = contrast @ beta
                    clustered_se = np.sqrt(contrast @ covariance @ contrast)
                    historical_se = np.sqrt(contrast @ bread @ contrast)
                    wi, bw = names.index("within"), names.index("between")
                    sensitivity = {}
                    if penalty == 0.0001:
                        coverage = "100pct_Strict" if limit == 0 else "95pct_ChronoNonAF"
                        key = (coverage, f"Matched_6h_vs_{hours}h", f"{window}h")
                        for index, term in [(wi, "7a_Mundlak_Within"), (bw, "7b_Mundlak_Between")]:
                            np.testing.assert_allclose(np.exp(beta[index]), frozen.loc[(*key, term), "hr"],
                                                       atol=1e-10, rtol=0)
                        if hours == 48 and limit == 0.05:
                            sensitivity = bootstrap_difference(sample, penalty)
                    rows.append(dict(
                        matched_window_hours=hours, evaluated_window_hours=window,
                        unknown_fraction_limit=limit, penalty=penalty, episodes=len(sample),
                        patients=len(np.unique(cluster)), events=int(sample["E"].sum()),
                        patients_with_events=len(np.unique(cluster[sample["E"].to_numpy(bool)])),
                        patients_with_density_variation=int(
                            (sample.groupby(["cohort", "patient_id"])["within"].nunique() > 1).sum()),
                        within_coefficient=beta[wi], between_coefficient=beta[bw], difference=difference,
                        clustered_var_within=covariance[wi, wi], clustered_var_between=covariance[bw, bw],
                        clustered_covariance=covariance[wi, bw], clustered_se=clustered_se,
                        historical_model_based_se=historical_se,
                        clustered_normal_p_diagnostic=2 * norm.sf(abs(difference / clustered_se)),
                        historical_normal_p_diagnostic=2 * norm.sf(abs(difference / historical_se)),
                        condition_number=np.linalg.cond(x - x.mean(axis=0)),
                        bread_condition_number=np.linalg.cond(bread),
                        **sensitivity,
                    ))
    output = Path(__file__).resolve().parents[1] / "results/clustered_mundlak_replay.csv"
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
