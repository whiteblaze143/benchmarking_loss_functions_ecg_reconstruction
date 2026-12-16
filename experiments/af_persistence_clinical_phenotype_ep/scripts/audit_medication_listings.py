"""Conservative medication listing normalization and aggregate cohort summaries."""
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

from audit_clinical_cohorts import clinical_sources
from fit_fixed_baseline import baseline, baseline_episodes, parent

# Explicit source spelling aliases. Brand substitutions are documented in the audit report.
GROUPS = {
    "class_ic": "propafenone flecainide pilsicainide",
    "class_ia": "cibenzoline",
    "class_ib": "aprindine",
    "class_iii": "amiodarone",
    "beta_blocker": "bisoprolol metoprolol carvedilol",
    "non_dhp_ccb": "verapamil",
    "other_calcium_channel_blocker": "amlodipine bepridil",
    "digoxin": "digoxin",
    "anticoagulant": "apixaban dabigatran edoxaban rivaroxaban warfarin",
    "ace_inhibitor": "perindopril ramipril trandolapril zofenopril",
    "arb": "olmesartan telmisartan valsartan",
    "mra": "spironolactone",
    "diuretic": "hydrochlorothiazide indapamide torasemide",
    "statin": "atorvastatin rosuvastatin",
    "diabetes_medication": "metformin",
    "thyroid_treatment": "levothyroxine thiamazole",
    "other": "moxonidine rilmenidine doxazosin clopidogrel methylprednisolone "
             "omeprazole pantoprazole esomeprazole allopurinol potassium",
}
CLASS = {name: group for group, names in GROUPS.items() for name in names.split()}
ALIASES = {
    "propafenoni": "propafenone", "flecainidi": "flecainide", "flekainidi": "flecainide",
    "frecainide": "flecainide", "amiodaroni": "amiodarone",
    "metoprololi": "metoprolol", "bisoprololi": "bisoprolol", "verapamili": "verapamil",
    "amlodipini": "amlodipine", "rivaroxabani": "rivaroxaban", "rivaroksabani": "rivaroxaban",
    "apixabani": "apixaban", "edoxabani": "edoxaban", "edoxabaini": "edoxaban",
    "perindoprili": "perindopril", "perindoproli": "perindopril", "perindroprili": "perindopril",
    "ramiprili": "ramipril", "trandolaprili": "trandolapril", "zofenorli": "zofenopril",
    "olmesartani": "olmesartan", "telmisartani": "telmisartan", "valsartani": "valsartan",
    "spironolactoni": "spironolactone", "indapamidi": "indapamide", "torasemidi": "torasemide",
    "hidrochlorotiazidi": "hydrochlorothiazide", "hydrochlorthiazidi": "hydrochlorothiazide",
    "hct": "hydrochlorothiazide", "atorvastatini": "atorvastatin", "rosuvastatini": "rosuvastatin",
    "rozuvostatini": "rosuvastatin", "rozuvastatini": "rosuvastatin",
    "rosuvastaitni": "rosuvastatin", "rosuvostatini": "rosuvastatin",
    "metformini": "metformin", "thyroxini": "levothyroxine", "levothyroxini": "levothyroxine",
    "thiamazoli": "thiamazole", "moxonidini": "moxonidine", "rilmenidini": "rilmenidine",
    "doxazosini": "doxazosin", "doksazosini": "doxazosin", "clopidogreli": "clopidogrel",
    "omeprasoli": "omeprazole", "esomeprasoli": "esomeprazole",
    "pantoprazoli": "pantoprazole", "allopurinoli": "allopurinol",
}
BRANDS = {"rytmonorm": ("propafenone",), "xarelto": ("rivaroxaban",),
          "medrol": ("methylprednisolone",), "alotendin": ("bisoprolol", "amlodipine")}
QUALIFIERS = set("x l et when as needed to restore rhythm morning evening dinner lunch half pill tablet mg supplements prn".split())
NUMBER = r"\d+(?:[.,]\d+)?"
ZENODO_FIELDS = ["antihypertensive_medication_text", "other_medication_text"]
SHDB_FIELDS = ["Antiarrhythmic_Drug_BB", "Antiarrhythmic_Drug_nonBB", "Anticoagulation"]


def parse(value, dose_unit=None):
    if pd.isna(value) or str(value).strip() in ("", "?"):
        return "unknown", []
    text = str(value).casefold().strip()
    if text in ("none", "no"):
        return "explicit_none", []
    rows = []
    for segment in re.split(r"(?<!\d),|,(?!\d)|[;\n]+", text):
        tokens = re.findall(r"[a-zà-ž]+", segment)
        compounds = {}
        unknown = []
        for token in tokens:
            if token in BRANDS:
                compounds.update(dict.fromkeys(BRANDS[token], "verified_brand"))
            elif token in ALIASES:
                compounds[ALIASES[token]] = "explicit_alias"
            elif token in CLASS:
                compounds[token] = "canonical"
            elif token not in QUALIFIERS:
                unknown.append(token)
        if not compounds or unknown:
            rows.append(dict(ingredient=None, confidence="unresolved", review="needs_review", segment=segment))
        frequency = re.match(rf"^\s*({NUMBER})\s*x\s*", segment)
        tail = segment[frequency.end():] if frequency else segment
        amounts = re.findall(NUMBER, tail)
        half = bool(re.search(r"\bhalf\s+(?:pill|tablet)\b", segment))
        prn = bool(re.search(r"\b(?:when needed|as needed|prn)\b", segment))
        restoration = "restore rhythm" in segment
        timing = "|".join(re.findall(r"\b(?:morning|lunch|dinner|evening)\b", segment))
        ambiguous = len(compounds) != 1 or len(amounts) > 1 or "/" in tail or bool(unknown)
        dose = float(amounts[0].replace(",", ".")) if len(amounts) == 1 and not ambiguous else None
        for ingredient, confidence in compounds.items():
            # The strength and half-tablet qualifier remain separate.
            rows.append(dict(ingredient=ingredient, drug_class=CLASS[ingredient], confidence=confidence,
                             review="needs_review" if ambiguous or half else "automated_unreviewed",
                             dose=dose, unit=dose_unit if dose is not None else None,
                             frequency=float(frequency[1].replace(",", ".")) if frequency else None,
                             timing=timing, half_tablet=half, prn=prn, rhythm_restoration=restoration,
                             combination=len(compounds) > 1, ambiguous_dose=ambiguous, segment=segment))
    return ("incomplete_parse" if any(row["ingredient"] is None for row in rows) else "listing"), rows


def normalized_listings(shdb, zenodo):
    rows, statuses = [], []
    for cohort, data, fields in [("ZENODO", zenodo, ZENODO_FIELDS), ("SHDB", shdb, SHDB_FIELDS)]:
        for record in data.to_dict("records"):
            if cohort == "ZENODO":
                patient_id = "ZENODO:" + str(record["subject_id"]).strip().zfill(3)
                identity = dict(cohort=cohort, patient_id=patient_id, record=patient_id.removeprefix("ZENODO:"))
            else:
                identity = dict(cohort=cohort, patient_id="SHDB:shdb_" + record["Subject_ID"],
                                record=record["Data_ID"])
            for column in fields:
                value = record[column]
                status, parsed = parse(value, "mg" if cohort == "ZENODO" else None)
                statuses.append(dict(**identity, source_field=column, status=status))
                rows.extend(dict(**identity, source_field=column, original_text=value, **entry) for entry in parsed)
    return pd.DataFrame(rows), pd.DataFrame(statuses)


def support_summary(eligible, medications, statuses, name):
    for cohort, keys in eligible.groupby("cohort"):
        source_keys = ["patient_id"] if cohort == "ZENODO" else ["patient_id", "record"]
        subset = keys[source_keys].drop_duplicates()
        observed = medications[medications.cohort == cohort].merge(subset, on=source_keys, validate="many_to_one")
        state = statuses[statuses.cohort == cohort].merge(subset, on=source_keys, validate="many_to_one")
        patient_count = subset.patient_id.nunique()
        for drug_class, drugs in GROUPS.items():
            if drug_class in ("other",):
                continue
            yield dict(cohort=cohort, population=name, feature=drug_class, patients=patient_count,
                       listed_patients=observed.loc[observed.ingredient.isin(drugs.split()), "patient_id"].nunique())
        for ingredient in ("propafenone", "amiodarone", "flecainide", "verapamil"):
            yield dict(cohort=cohort, population=name, feature=ingredient, patients=patient_count,
                       listed_patients=observed.loc[observed.ingredient == ingredient, "patient_id"].nunique())
        flags = {
            "class_i_iii": observed.drug_class.isin(["class_ia", "class_ib", "class_ic", "class_iii"]),
            "prn_or_rhythm_restoration": observed.prn.eq(True) | observed.rhythm_restoration.eq(True),
            "scheduled_class_i_iii": (observed.drug_class.isin(["class_ia", "class_ib", "class_ic", "class_iii"])
                                      & observed.frequency.notna() & observed.prn.eq(False)
                                      & observed.rhythm_restoration.eq(False)),
        }
        for field, mask in flags.items():
            yield dict(cohort=cohort, population=name, feature=field, patients=patient_count,
                       listed_patients=observed.loc[mask, "patient_id"].nunique())
        av_nodal = observed[observed.drug_class.isin(["beta_blocker", "non_dhp_ccb", "digoxin"])]
        multiple = av_nodal.groupby("patient_id").ingredient.nunique().gt(1).sum()
        yield dict(cohort=cohort, population=name, feature="multiple_av_nodal_agents",
                   patients=patient_count, listed_patients=int(multiple))
        affected = state[state.status.isin(["unknown", "incomplete_parse"])]
        for field, group in affected.groupby("source_field"):
            yield dict(cohort=cohort, population=name, feature=f"{field}_missing_or_unresolved",
                       patients=patient_count, listed_patients=group.patient_id.nunique())


def main():
    shdb, _, zenodo, _, source = clinical_sources()
    medications, status = normalized_listings(shdb, zenodo)
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    manifest = manifest[manifest.cohort.isin(["ZENODO", "SHDB"])]
    populations = {"all_source": source[source.cohort.isin(["ZENODO", "SHDB"])],
                   "strict_6h": manifest[manifest.is_strict_6h_manifest]}
    for hours in (24, 48, 72):
        populations[f"rolling_{hours}h"] = manifest[
            manifest[f"density_unk_as_nonaf_{hours}h"].notna()
            & (manifest[f"unk_frac_{hours}h"] <= 0.05 + 1e-9)]
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    rhythm = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    fixed = baseline_episodes(pd.concat([holter[holter.cohort == "SHDB"], rhythm], ignore_index=True))
    populations.update({f"fixed_{hours}h": frame for hours, frame in fixed.groupby("baseline_hours")})
    summary = [row for name, eligible in populations.items()
               for row in support_summary(eligible, medications, status, name)]
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(summary).to_csv(out / "medication_listing_support.csv", index=False)
    medications.groupby(["cohort", "confidence", "review"]).size().rename("parsed_entries").to_csv(
        out / "medication_parsing_audit.csv")
    # Store the reproducible review queue and source text outside the repository, mode 0600.
    for name, table in [("medication_listings_private.csv", medications), ("medication_status_private.csv", status)]:
        with tempfile.NamedTemporaryFile(mode="w", dir=parent.MULTI_LOCAL, delete=False) as handle:
            table.to_csv(handle, index=False)
        os.replace(handle.name, parent.MULTI_LOCAL / name)


if __name__ == "__main__":
    main()
