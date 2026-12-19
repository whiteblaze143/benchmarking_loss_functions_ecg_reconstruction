"""Create a cohort-level summary of Zenodo v6 clinical characteristics.

Only aggregate values are written to the repository. Patient IDs and free-text
medication entries are used transiently for validation and are never exported.
"""
from __future__ import annotations

import csv
import math
import re
import statistics
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
ZDIR = Path("/data/mithunmanivannan/datasets/zenodo_23921320")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_index(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter) - ord("A") + 1
    return value - 1


def workbook_rows(path: Path) -> list[list[str]]:
    with zipfile.ZipFile(path) as book:
        strings_root = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
                   for si in strings_root.findall("m:si", NS)]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//m:sheetData/m:row", NS):
        cells = {}
        for cell in row.findall("m:c", NS):
            v = cell.find("m:v", NS)
            if v is None:
                value = "".join(t.text or "" for t in cell.iter(f"{{{NS['m']}}}t"))
            elif cell.attrib.get("t") == "s":
                value = strings[int(v.text)]
            else:
                value = v.text or ""
            cells[col_index(cell.attrib["r"])] = value.strip()
        rows.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
    return rows


def numeric(value: str) -> float | None:
    if value in ("", "?"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def add(rows: list[dict[str, str]], characteristic: str, value: str,
        available: int, missing: int) -> None:
    rows.append({
        "characteristic": characteristic,
        "summary": value,
        "available_n": str(available),
        "missing_n": str(missing),
    })


def main() -> None:
    raw = workbook_rows(ZDIR / "subject_info.xlsx")
    header1, header2 = raw[0], raw[1]
    records = raw[2:]
    ids = [r[0].zfill(2) for r in records if r and r[0]]
    files = sorted(p.stem.removesuffix("_ECG") for p in ZDIR.glob("*_ECG.mat"))
    assert len(ids) == 39 and len(set(ids)) == 39
    assert sorted(f"{int(i):03d}" for i in ids) == files
    assert files == [f"{i:03d}" for i in range(1, 40)]

    merged_headers = [header2[i] or header1[i] if i < len(header1) else header2[i]
                      for i in range(max(len(header1), len(header2)))]
    rows: list[dict[str, str]] = []

    numeric_fields = [(2, "Age, years"), (3, "Height, cm"), (4, "Weight, kg")]
    for col, label in numeric_fields:
        values = [numeric(r[col]) for r in records]
        vals = [v for v in values if v is not None]
        add(rows, label,
            f"median {statistics.median(vals):.1f} (IQR {quantile(vals, .25):.1f}–{quantile(vals, .75):.1f}); mean {statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f}; range {min(vals):.1f}–{max(vals):.1f}",
            len(vals), len(records) - len(vals))

    heights = [numeric(r[3]) for r in records]
    weights = [numeric(r[4]) for r in records]
    bmis = [w / (h / 100) ** 2 for h, w in zip(heights, weights)
            if h is not None and w is not None]
    add(rows, "BMI, kg/m² (calculated from height and weight)",
        f"median {statistics.median(bmis):.1f} (IQR {quantile(bmis, .25):.1f}–{quantile(bmis, .75):.1f})",
        len(bmis), len(records) - len(bmis))

    categories = {
        1: ("Sex", {0: "Male", 1: "Female"}),
        5: ("Alcohol consumption", {0: "Abstinent", 1: "Currently non-consuming", 2: "Less than weekly", 3: "More than weekly", 4: "Several times weekly"}),
        28: ("Diagnosed hypertension stage", {0: "None", 1: "Stage I", 2: "Stage II", 3: "Stage III"}),
    }
    for col, (label, levels) in categories.items():
        vals = [numeric(r[col]) for r in records]
        known = [int(v) for v in vals if v is not None]
        missing = len(records) - len(known)
        for code, name in levels.items():
            count = known.count(code)
            add(rows, f"{label}: {name}", f"{count}/{len(known)} ({100*count/len(known):.1f}%)" if known else "not available", len(known), missing)

    for col in range(6, 28):
        label = merged_headers[col] or f"Clinical field {col + 1}"
        vals = [r[col] if col < len(r) else "" for r in records]
        known = [v for v in vals if v not in ("", "?")]
        count = sum(v == "1" for v in known)
        add(rows, label, f"{count}/{len(known)} ({100*count/len(known):.1f}%) positive" if known else "not available", len(known), len(records) - len(known))

    for col, label in [(29, "Antihypertensive treatment"),
                       (30, "Antihypertensive medication text recorded"),
                       (31, "Other medication text recorded")]:
        vals = [r[col] if col < len(r) else "" for r in records]
        known = [v for v in vals if v not in ("", "?")]
        count = sum(v == "1" for v in known) if col == 29 else sum(bool(v) for v in known)
        add(rows, label, f"{count}/{len(known)} ({100*count/len(known):.1f}%)" if known else "not available", len(known), len(records) - len(known))

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "zenodo_baseline_clinical_characteristics_aggregate.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["characteristic", "summary", "available_n", "missing_n"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Cohort aggregate written: {csv_path}; n={len(records)}; crosswalk IDs={len(ids)}, ECG files={len(files)}")
    for r in rows[:5]:
        print(f"{r['characteristic']}: {r['summary']} (available {r['available_n']}, missing {r['missing_n']})")


if __name__ == "__main__":
    main()
