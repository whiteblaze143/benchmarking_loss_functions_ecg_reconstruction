import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_medication_listings import parse


def test_blank_and_explicit_none_differ():
    assert parse(None) == ("unknown", [])
    assert parse("?") == ("unknown", [])
    assert parse("none") == ("explicit_none", [])


def test_decimal_comma_frequency_and_half_tablet_are_retained():
    status, (row,) = parse("1 x bisoprololi 2,5 (morning) half pill", "mg")
    assert status == "listing"
    assert (row["ingredient"], row["dose"], row["unit"]) == ("bisoprolol", 2.5, "mg")
    assert (row["frequency"], row["timing"], row["half_tablet"]) == (1, "morning", True)


def test_combination_strengths_are_not_assigned_to_ingredients():
    _, rows = parse("1 x Alotendin 10/5 (evening)", "mg")
    assert {row["ingredient"] for row in rows} == {"bisoprolol", "amlodipine"}
    assert all(row["dose"] is None and row["combination"] and row["ambiguous_dose"] for row in rows)
    assert next(row["drug_class"] for row in rows if row["ingredient"] == "amlodipine") != "non_dhp_ccb"


def test_prn_and_rhythm_restoration_are_separate_flags():
    _, (prn,) = parse("propafenoni 150 as needed", "mg")
    _, (restore,) = parse("Rytmonorm 300 to restore rhythm", "mg")
    assert prn["prn"] and not prn["rhythm_restoration"]
    assert restore["rhythm_restoration"] and not restore["prn"]


def test_novel_spelling_is_left_unresolved():
    status, rows = parse("metaaprolol 50", "mg")
    assert status == "incomplete_parse"
    assert rows[0]["ingredient"] is None
