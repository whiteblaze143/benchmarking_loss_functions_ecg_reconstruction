"""Synthetic tests for workbook duration and boundary-coverage semantics."""
import datetime as dt
import importlib.util
import unittest
from pathlib import Path

import openpyxl
import pandas as pd

base = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit", base / "07_corrected_validation_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def independent_seconds(value, epoch):
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return openpyxl.utils.datetime.to_excel(value, epoch) * 86400
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, dt.time):
        return dt.timedelta(hours=value.hour, minutes=value.minute, seconds=value.second,
                            microseconds=value.microsecond).total_seconds()
    if isinstance(value, (int, float)):
        return value * 86400
    fields = str(value).split(":")
    if len(fields) != 3:
        raise ValueError("Expected a duration in H:M:S format")
    return 3600 * int(fields[0]) + 60 * int(fields[1]) + float(fields[2])


class BoundaryChecks(unittest.TestCase):
    def test_excel_duration_types(self):
        epoch = dt.datetime(1899, 12, 30)
        self.assertEqual(independent_seconds(dt.time(1, 2, 3), epoch), 3723)
        self.assertEqual(independent_seconds(dt.timedelta(days=1, seconds=20), epoch), 86420)
        self.assertEqual(independent_seconds(1.5, epoch), 129600)
        self.assertEqual(independent_seconds("29:59:44", epoch), 107984)
        self.assertAlmostEqual(independent_seconds(dt.datetime(1900, 1, 1, 12, 38, 58), epoch), 131938)

    def test_clipping_and_reference_boundary(self):
        annotation = [(10, 20)]
        predicted = [(5, 25)]
        clipped = audit.intersect_intervals(predicted, annotation)
        self.assertEqual(clipped, annotation)
        self.assertEqual(clipped[0][1] - annotation[0][1], 0)
        self.assertEqual(predicted[0][1] - annotation[0][1], 5)

    def test_usable_mask(self):
        usable = [(0, 10), (12, 20)]
        self.assertFalse(any(a < 10 < b for a, b in usable))
        self.assertFalse(any(a < 11 < b for a, b in usable))
        self.assertTrue(any(a < 13 < b for a, b in usable))
        self.assertEqual(audit.intersect_intervals([(2, 18)], usable), [(2, 10), (12, 18)])


if __name__ == "__main__":
    unittest.main()
