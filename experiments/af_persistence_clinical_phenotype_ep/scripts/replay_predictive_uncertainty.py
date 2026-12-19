"""Replay frozen multiscale contrasts with matching point and interval aggregation."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from macro_bootstrap import paired_macro_bootstrap

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "af_density_multiday_termination/scripts"))
parent = importlib.import_module("03_multiscale_prediction_and_robustness")


def replay_regime(data, regime, w_tag, ds_c, bs_c, dl_c, bl_c, cv_mode, frozen, rows):
    data = data.reset_index(drop=True)
    data["w6h_burden"] = data[bs_c]
    data["w6h_density_fill"] = data[ds_c]
    data["delta_scale"] = data[ds_c] - data[dl_c]
    time = np.maximum(data.remaining_sec.to_numpy(), 1e-3)
    event = data.terminated.to_numpy(int)
    cohort, patient = data.cohort.to_numpy(), data.patient_id.to_numpy()
    external = cv_mode == "LOCO"
    strata = cohort if external else np.zeros(len(data), dtype=int)
    aggregation = "cohort_macro" if external else "episode_pooled"
    uncertainty = "fixed_loco_predictions" if external else "fixed_grouped_cv_predictions"
    frozen = frozen[frozen.regime == regime].set_index(["model", "arm"])
    pers_cols = parent.LOCKED_ARMS["A5_ConvHistory_Pers"]
    avail_extra = ["avail_d48h", "b48h_zero"] if w_tag == "48h_avail" else []
    arm_specs = [
        ("A_Short6h_BurdenDensity", [bs_c, "w6h_zero", ds_c]),
        ("B_LongW_BurdenDensity", [bl_c, dl_c] + avail_extra),
        ("C_Joint_Short_Long", [bs_c, "w6h_zero", ds_c, bl_c, dl_c] + avail_extra),
        ("E_ConvPers_A5", pers_cols),
        ("F_E_plus_Short6h_Density", pers_cols + [ds_c]),
        ("G_E_plus_LongW_Density", pers_cols + [dl_c] + avail_extra),
        ("H_E_plus_Multiscale_Density", pers_cols + [ds_c, dl_c, "delta_scale"] + avail_extra),
    ]
    arms = dict(arm_specs)
    repetitions = 2200
    for model in ("M03_RegDiscreteLogit", "M17_LogisticHazard"):
        predictions = {arm: parent.eval_cv_predictions(data, model, cols, cv_mode)
                       for arm, cols in arms.items()}

        def outcomes(idx):
            return parent.corrected_ipcw_B_numpy(time[idx], event[idx], parent.HORIZON)[1:]

        def auc(pred, idx, outcome, weight):
            return parent.fast_weighted_auroc_and_briers(outcome, weight, pred[idx])[0]

        estimates = {}
        for arm, pred in predictions.items():
            values = []
            for label in np.unique(strata):
                idx = np.flatnonzero(strata == label)
                values.append(auc(pred, idx, *outcomes(idx)))
            estimates[arm] = np.mean(values)
            np.testing.assert_allclose(estimates[arm], frozen.loc[(model, arm), "auroc_corrected"],
                                       rtol=0, atol=1e-12)

        for comp_arm in arms:
            if comp_arm.startswith(("A_", "E_")):
                continue
            ref_arm = "A_Short6h_BurdenDensity" if comp_arm.startswith(("B_", "C_")) else "E_ConvPers_A5"

            def score(idx, _cohort_index):
                outcome, weight = outcomes(idx)
                if len(np.unique(outcome[weight > 0])) < 2:
                    return np.nan
                return (auc(predictions[comp_arm], idx, outcome, weight)
                        - auc(predictions[ref_arm], idx, outcome, weight))

            point, lo, hi, direction, valid = paired_macro_bootstrap(
                strata, patient, score, repetitions=repetitions)
            np.testing.assert_allclose(point, frozen.loc[(model, comp_arm), "delta_vs_E_A5"],
                                       rtol=0, atol=1e-12)
            rows.append(dict(regime=regime, model=model, reference_arm=ref_arm,
                             comparison_arm=comp_arm, metric="AUROC_60m", aggregation=aggregation,
                             uncertainty=uncertainty, episodes=len(data),
                             patients=data.patient_id.nunique(), cohorts=data.cohort.nunique(),
                             estimate_reference=estimates[ref_arm], estimate_comparison=estimates[comp_arm],
                             delta=point, ci_lower=lo, ci_upper=hi,
                             bootstrap_direction_proportion=direction,
                             valid_replicates=valid, invalid_replicates=repetitions - valid))


def main():
    df = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    frozen = pd.read_csv(root / "af_density_multiday_termination/results/multiscale_prediction_benchmark.csv")
    df["avail_d48h"] = df.density_unk_as_nonaf_48h.notna().astype(float)
    df["b48h_fill"] = df.burden_full_48h.fillna(0.0)
    df["b48h_zero"] = (df.b48h_fill <= 1e-12).astype(float)
    df["d48h_kc_fill"] = np.where(df.b48h_zero, 0.0, df.density_unk_as_nonaf_48h.fillna(1.0))
    df["d6h_fill"] = np.where(df.burden_full_6h.fillna(0.0) <= 1e-12, 0.0,
                              df.density_strict100_6h.fillna(1.0))
    internal = "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"
    zenodo = df.cohort == "ZENODO"
    regimes = []
    for name, window, density, burden, eligibility in [
        ("Matched_48h_95pct_ChronoNonAF_PtGroupedCV", "48h", "density_unk_as_nonaf", "burden_full", True),
        ("Matched_48h_95pct_UnkAsAF_PtGroupedCV", "48h", "density_unk_as_af", "burden_unk_as_af", True),
        ("Matched_48h_95pct_AgreeBridge_PtGroupedCV", "48h", "density_unk_agree_bridge", "burden_full", True),
        ("Matched_48h_95pct_ZenodoOnly_PtGroupedCV", "48h", "density_unk_as_nonaf", "burden_full", zenodo),
        ("Matched_72h_95pct_ZenodoInternalCV", "72h", "density_unk_as_nonaf", "burden_full", zenodo),
    ]:
        short_density, long_density = f"{density}_6h", f"{density}_{window}"
        mask = (eligibility & (df.unk_frac_6h <= 0.05) & (df[f"unk_frac_{window}"] <= 0.05)
                & df[short_density].notna() & df[long_density].notna())
        regimes.append((name, df[mask], window, short_density, f"{burden}_6h",
                        long_density, f"{burden}_{window}", internal))

    strict_24h = df.density_strict100_6h.notna() & df.density_strict100_24h.notna()
    regimes.extend([
        ("Matched_24h_100pct_LOCO", df[strict_24h], "24h", "density_strict100_6h",
         "burden_full_6h", "density_strict100_24h", "burden_full_24h", "LOCO"),
        ("4Cohort_Strict6h_LOCO_MultiscaleAvail", df[df.is_strict_6h_manifest], "48h_avail",
         "d6h_fill", "burden_full_6h", "d48h_kc_fill", "b48h_fill", "LOCO"),
    ])

    rows = []
    for regime, data, w_tag, ds_c, bs_c, dl_c, bl_c, cv_mode in regimes:
        replay_regime(data, regime, w_tag, ds_c, bs_c, dl_c, bl_c, cv_mode, frozen, rows)
        print(f"Verified {regime}", flush=True)
    output = Path(__file__).resolve().parents[1] / "results/predictive_uncertainty_replay.csv"
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
