"""Describe selection into provisional ECG candidate availability."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_clinical_cohorts import clinical_sources
from fit_clinical_sensitivities import clinical_table
from replay_predictive_uncertainty import parent

KEY = ["cohort", "patient_id", "record", "onset_sec"]


def assemble(features, manifest, metadata, medications):
    first = features[(features.start_sec == 0) & (features.end_sec == 60)].copy()
    source = manifest[manifest.is_strict_6h_manifest].copy()
    for frame in (first, source):
        frame["record"] = frame.record.astype(str)
    cols = KEY + ["terminated", "remaining_sec", "dur_sec", "unk_frac_6h",
                  "burden_full_6h", "density_strict100_6h"]
    joined = first.merge(source[cols], on=KEY, validate="one_to_one", how="outer", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("ECG windows and strict manifest differ")
    target = joined.terminated.eq(1) & joined.remaining_sec.le(3600)
    if not joined.termination_60min.eq(target).all():
        raise ValueError("Horizon event disagrees with the manifest")
    joined["outcome"] = np.select(
        [target, joined.remaining_sec.ge(3600)],
        ["terminated_within_60m", "known_persistent_60m"], default="censored_before_60m",
    )
    linked = []
    for cohort, group in joined.groupby("cohort"):
        meta = metadata[metadata.cohort.eq(cohort)]
        med = medications[medications.cohort.eq(cohort)]
        keys = ["cohort", "patient_id"] if cohort == "ZENODO" else ["cohort", "patient_id", "record"]
        if cohort == "ZENODO":
            meta = meta.drop(columns="record")
            med = med.drop(columns="record")
        group = group.merge(meta[keys + ["age", "sex", "bmi"]], on=keys, how="left",
                            validate="many_to_one")
        group = group.merge(med[keys + ["rhythm_listing_conservative", "beta_blocker"]],
                            on=keys, how="left", validate="many_to_one")
        linked.append(group)
    return pd.concat(linked, ignore_index=True)


def summaries(data):
    data = data.copy()
    data["candidate_status"] = np.where(data.status.eq("automatic_candidate"), "passes", "does_not_pass")
    rows = []
    for (cohort, status), group in data.groupby(["cohort", "candidate_status"]):
        patient = group.groupby("patient_id", sort=True)
        # Cohort-specific patient means retain repeated recordings without episode weighting.
        patient_age = patient.age.mean()
        patient_bmi = patient.bmi.mean()
        patient_female = patient.sex.apply(lambda values: values.eq("female").any())
        patient_sex_known = patient.sex.count().gt(0)
        rhythm = patient.rhythm_listing_conservative.max()
        beta = patient.beta_blocker.max()
        rows.append(dict(
            cohort=cohort, candidate_status=status, episodes=len(group), patients=patient.ngroups,
            terminated_within_60m=int(group.outcome.eq("terminated_within_60m").sum()),
            known_persistent_60m=int(group.outcome.eq("known_persistent_60m").sum()),
            censored_before_60m=int(group.outcome.eq("censored_before_60m").sum()),
            median_episode_duration_min=group.dur_sec.median() / 60,
            median_burden_6h=group.burden_full_6h.median(),
            density_known_episodes=int(group.density_strict100_6h.notna().sum()),
            median_density_6h=group.density_strict100_6h.median(),
            median_unknown_fraction_6h=group.unk_frac_6h.median(),
            age_known_patients=int(patient_age.notna().sum()), mean_patient_age=patient_age.mean(),
            sex_known_patients=int(patient_sex_known.sum()), female_patients=int(patient_female.sum()),
            bmi_known_patients=int(patient_bmi.notna().sum()), median_patient_bmi=patient_bmi.median(),
            rhythm_status_known_patients=int(rhythm.notna().sum()), rhythm_listed_patients=int(rhythm.eq(1).sum()),
            beta_listed_patients=int(beta.eq(1).sum()),
        ))
    return pd.DataFrame(rows)


def main():
    features = pd.read_csv(parent.MULTI_LOCAL / "early_ecg_candidates_private.csv")
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    _, _, _, _, metadata = clinical_sources()
    medication = clinical_table()
    joined = assemble(features, manifest, metadata, medication)
    results = summaries(joined)
    results.to_csv(Path(__file__).resolve().parents[1] / "results/early_ecg_selection.csv", index=False)


if __name__ == "__main__":
    main()
