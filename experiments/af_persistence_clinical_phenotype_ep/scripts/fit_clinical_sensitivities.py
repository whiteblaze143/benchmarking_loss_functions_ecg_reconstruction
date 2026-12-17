"""Cohort-specific, matched clinical and medication sensitivity analyses."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from audit_clinical_cohorts import clinical_sources
from audit_medication_listings import normalized_listings
from clustered_cox import cluster_covariance
from fit_fixed_baseline import baseline, baseline_episodes, parent

KEY = ["cohort", "patient_id", "record"]
CORE = ["density_10", "burden_10"]
DEMOGRAPHICS = ["age", "female"]
TREATMENTS = ["rhythm_listing", "rate_listing"]
COMPACT = DEMOGRAPHICS + TREATMENTS
ARMS = {
    "C0": [], "C1": DEMOGRAPHICS, "C2": DEMOGRAPHICS + ["bmi"],
    "C3": DEMOGRAPHICS + ["hf"], "C4": DEMOGRAPHICS + ["af_history_months"],
    "C5": DEMOGRAPHICS + ["lad", "lvef"], "C6": DEMOGRAPHICS + ["prior_ablation"],
    "C7": DEMOGRAPHICS + ["rhythm_listing"], "C8": DEMOGRAPHICS + ["rate_listing"],
    "C9": DEMOGRAPHICS + ["hypertension"], "C10": COMPACT,
    "C11": COMPACT + ["conventional_count", "conventional_duration"],
    "C12": COMPACT + ["conventional_count", "conventional_duration", "resolved_count", "resolved_rate"],
    "C7_conservative": DEMOGRAPHICS + ["rhythm_listing_conservative"],
}
RHYTHM = ["class_ia", "class_ib", "class_ic", "class_iii"]
RATE = ["beta_blocker", "non_dhp_ccb", "digoxin"]


def clinical_table():
    shdb, _, zenodo, _, source = clinical_sources()
    meds, status = normalized_listings(shdb, zenodo)
    echo_date = pd.to_datetime(shdb.Echo_Date, errors="raise")
    holter_date = pd.to_datetime(shdb.Date_Holter, errors="raise")
    echo_before = echo_date < holter_date
    diagnosis_before = pd.to_datetime(shdb.Date_of_First_Diagnosis_of_AF_AFL, errors="raise") < holter_date
    shdb_features = pd.DataFrame(dict(
        cohort="SHDB", record=shdb.Data_ID,
        lad=pd.to_numeric(shdb.Echo_LAD).where(echo_before),
        lvef=pd.to_numeric(shdb.Echo_LVEF).where(echo_before),
        af_history_months=pd.to_numeric(shdb.AF_Duration_Months).where(diagnosis_before),
        prior_ablation=shdb.Previous_AF_Ablation.map({"True": 1, "False": 0}),
        hypertension=shdb.HTN.map({"True": 1, "False": 0}),
    ))
    zenodo_features = pd.DataFrame(dict(
        cohort="ZENODO", record=zenodo.subject_id.astype(str).str.strip().str.zfill(3),
        hypertension=pd.to_numeric(zenodo.hypertension_stage).gt(0).astype(float)
        .where(zenodo.hypertension_stage.notna()),
    ))
    source = source.merge(pd.concat([shdb_features, zenodo_features]), on=["cohort", "record"],
                          how="left", validate="one_to_one")
    source["female"] = source.sex.map({"male": 0, "female": 1})
    med_rows = []
    for key, group in status.groupby(KEY):
        mask = meds.cohort.eq(key[0]) & meds.patient_id.eq(key[1]) & meds.record.eq(key[2])
        items = meds[mask]
        rhythm = items[items.drug_class.isin(RHYTHM)]
        has_rhythm = not rhythm.empty
        fields = group if key[0] == "ZENODO" else group[group.source_field == "Antiarrhythmic_Drug_nonBB"]
        unknown = fields.status.isin(["unknown", "incomplete_parse"]).any()
        med_rows.append(dict(
            zip(KEY, key), rhythm_listing=int(has_rhythm),
            rate_listing=int(items.drug_class.isin(RATE).any()),
            rhythm_listing_conservative=float(has_rhythm) if has_rhythm or not unknown else np.nan,
            class_ic=int(items.drug_class.eq("class_ic").any()), class_iii=int(items.drug_class.eq("class_iii").any()),
            beta_blocker=int(items.drug_class.eq("beta_blocker").any()),
            scheduled_rhythm=int((rhythm.frequency.notna() & rhythm.prn.eq(False)
                                  & rhythm.rhythm_restoration.eq(False)).any()),
            prn_rhythm=int((rhythm.prn.eq(True) | rhythm.rhythm_restoration.eq(True)).any()),
        ))
    source = source.merge(pd.DataFrame(med_rows), on=KEY, how="left", validate="one_to_one")
    fields = sorted(set(sum(ARMS.values(), []) + ["class_ic", "class_iii", "beta_blocker",
                                                 "scheduled_rhythm", "prn_rhythm"])
                    - {"conventional_count", "conventional_duration", "resolved_count", "resolved_rate"})
    return source[KEY + fields]


def build_samples():
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    for window in (6, 12, 24, 36, 48, 72, 96, 120, 144, 168):
        tag = f"{window}h"
        subset = manifest[manifest[f"unk_frac_{tag}"] <= 0.05 + 1e-9].copy()
        subset["density_10"] = subset[f"density_unk_as_nonaf_{tag}"] / 0.1
        subset["burden_10"] = subset[f"burden_full_{tag}"] / 0.1
        subset["conventional_count"] = np.log1p(subset[f"n_runs_{tag}"])
        subset["conventional_duration"] = np.log1p(subset[f"mean_run_sec_{tag}"])
        subset["resolved_count"] = subset.f4_n_prior_resolved_60m
        subset["resolved_rate"] = (subset.f4_n_prior_term_60m + 1) / (subset.resolved_count + 2)
        yield "rolling", window, subset.dropna(subset=CORE)
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    fixed = baseline_episodes(pd.concat([holter, zenodo], ignore_index=True))
    fixed["density_10"], fixed["burden_10"] = fixed.base_density / 0.1, fixed.base_burden / 0.1
    fixed["conventional_count"], fixed["conventional_duration"] = fixed.base_log_runs, fixed.base_log_exact_duration
    fixed["resolved_count"] = fixed.base_resolved
    fixed["resolved_rate"] = (fixed.base_terminated + 1) / (fixed.base_resolved + 2)
    for window, data in fixed.groupby("baseline_hours"):
        yield "fixed", window, data


def fit_density(data, columns, penalty):
    result = parent.fit_cox(data, columns, strata_col=None, pen=penalty)
    if result is None:
        return dict(status="insufficient_support_or_fit_failed")
    model, subset, kept = result
    if set(kept) != set(columns):
        return dict(status="constant_covariate")
    beta = model.params_.loc[kept].to_numpy()
    bread = model.variance_matrix_.loc[kept, kept].to_numpy()
    index = kept.index("density_10")
    covariance = cluster_covariance(subset[kept].to_numpy(), subset["T"].to_numpy(),
                                    subset["E"].to_numpy(bool), np.zeros(len(subset)),
                                    subset.patient_id.to_numpy(), beta, bread)
    se = np.sqrt(covariance[index, index])
    return dict(status="exploratory", log_hr=beta[index], clustered_se=se,
                diagnostic_p=2 * norm.sf(abs(beta[index] / se)) if se > 0 else np.nan)


def matched_fits(data, analysis, window, cohort):
    for arm, covariates in ARMS.items():
        columns = CORE + covariates
        supported = data.dropna(subset=columns)
        patients = supported.patient_id.nunique()
        common = dict(analysis=analysis, window_hours=window, cohort=cohort, arm=arm,
                      episodes=len(supported), patients=patients, terminations=int(supported["E"].sum()),
                      patients_with_termination=supported.loc[supported["E"] == 1, "patient_id"].nunique(),
                      covariates="|".join(columns))
        if not patients:
            yield dict(**common, status="covariates_unavailable")
            continue
        for penalty in (0.001, 0.05):
            fit = fit_density(supported, columns, penalty)
            reference = fit_density(supported, CORE, penalty) if arm != "C0" and "log_hr" in fit else fit
            yield dict(**common, penalty=penalty, **fit,
                       matched_reference_log_hr=reference.get("log_hr") if "log_hr" in fit else np.nan)


def medication_groups(data, analysis, window, cohort):
    if data.rhythm_listing.isna().all():
        return
    groups = {
        "all": data, "rhythm_listed": data[data.rhythm_listing.eq(1)],
        "rhythm_not_documented": data[data.rhythm_listing.eq(0)],
        "scheduled": data[data.scheduled_rhythm.eq(1)], "excluding_explicit_prn": data[data.prn_rhythm.eq(0)],
        "class_ic": data[data.class_ic.eq(1)], "class_iii": data[data.class_iii.eq(1)],
        "beta_blocker_listed": data[data.beta_blocker.eq(1)],
        "beta_blocker_not_documented": data[data.beta_blocker.eq(0)],
        "rhythm_and_rate_listed": data[data.rhythm_listing.eq(1) & data.rate_listing.eq(1)],
        "conservative_status_known": data[data.rhythm_listing_conservative.notna()],
    }
    for name, group in groups.items():
        descriptors = group.groupby("patient_id")[CORE + ["conventional_count", "conventional_duration",
                                                            "resolved_rate"]].mean()
        result = fit_density(group, CORE, 0.05)
        fields = {"mean_patient_density": ("density_10", 10), "mean_patient_burden": ("burden_10", 10),
                  "mean_patient_log_episode_count": ("conventional_count", 1),
                  "mean_patient_log_duration": ("conventional_duration", 1),
                  "mean_patient_smoothed_prior_outcome_rate": ("resolved_rate", 1)}
        summaries = {}
        for output, (source, divisor) in fields.items():
            count = int(descriptors[source].notna().sum())
            summaries[output + "_patients"] = count
            summaries[output] = descriptors[source].mean() / divisor if count >= 5 else np.nan
        yield dict(analysis=analysis, window_hours=window, cohort=cohort, subgroup=name,
                   episodes=len(group), patients=len(descriptors), terminations=int(group["E"].sum()),
                   **summaries, **result)


def main():
    source = clinical_table()
    rows, groups = [], []
    for analysis, window, data in build_samples():
        data["T"] = data.remaining_sec.clip(lower=1e-3)
        data["E"] = data.terminated.astype(int)
        for cohort, sample in data.groupby("cohort"):
            keys = ["cohort", "patient_id"] if cohort == "ZENODO" else KEY
            metadata = source[source.cohort == cohort].drop(columns=["record"] if cohort == "ZENODO" else [])
            linked = sample.merge(metadata, on=keys, how="left", validate="many_to_one")
            rows.extend(matched_fits(linked, analysis, window, cohort))
            groups.extend(medication_groups(linked, analysis, window, cohort))
        print(f"Verified {analysis} {window}h clinical sensitivity", flush=True)
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(rows).to_csv(out / "clinical_adjustment_cox.csv", index=False)
    medication = pd.DataFrame(groups)
    medication.to_csv(out / "medication_sensitivity_cox.csv", index=False)


if __name__ == "__main__":
    main()
