import importlib.util
import unittest
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parents[1] / "scripts"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, S / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


iv = load("iv", "01_build_intervals.py")
gate = load("gate", "02_build_blinded_manifest.py")
CFG = dict(minimum_patients=20, minimum_per_landmark_state=5, minimum_density_range=.1,
           minimum_density_below_099=5, minimum_residual_density_sd=.05, maximum_leverage=.95,
           minimum_residual_df=16)


class StageADefects(unittest.TestCase):
    def test_signed_monotonicity_unsigned_wraparound(self):
        # uint64 diff of a decreasing pair wraps to a huge positive number; must still be rejected
        self.assertFalse(iv.strictly_increasing_signed(np.array([5, 3, 9], dtype=np.uint64)))
        self.assertTrue(iv.strictly_increasing_signed(np.array([1, 3, 9], dtype=np.uint64)))
        self.assertFalse(iv.strictly_increasing_signed(np.array([1, 1, 2])))
        self.assertFalse(iv.strictly_increasing_signed(np.array([1., np.nan, 2.])))

    def test_edge_fill_only_true_recording_edge(self):
        # leading edge gap of 2.000 s at true recording start is filled; 2.001 s is not
        for gap, expect in ((2.000, True), (2.001, False)):
            segs = [(0.0, gap, "unknown", "recording_edge"), (gap, 100.0, "af", None)]
            out, idx = iv.fill_outer_edges_strict(segs, 2.0, 0.0, 100.0, 0.0, 100.0, (True, True))
            self.assertEqual(bool(idx), expect)
            if expect:
                self.assertEqual(out[0][3], "imputed_edge")

    def test_edge_fill_never_overwrites_internal_or_other_reasons(self):
        for reason in ("quality_rejection", "invalid_annotation", "missing_waveform", "unverified_interbeat_gap"):
            segs = [(0.0, 1.0, "unknown", reason), (1.0, 100.0, "nonaf", None)]
            out, idx = iv.fill_outer_edges_strict(segs, 2.0, 0.0, 100.0, 0.0, 100.0, (True, True))
            self.assertEqual(idx, [])
            self.assertEqual(out[0][2], "unknown")

    def test_edge_fill_requires_actual_recording_boundary_not_window_boundary(self):
        # trailing gap ends at the analysis-window/landmark boundary, but the recording continues past it
        segs = [(0.0, 99.0, "af", None), (99.0, 100.0, "unknown", "recording_edge")]
        out, idx = iv.fill_outer_edges_strict(segs, 2.0, 0.0, 500.0, 0.0, 100.0, (True, True))
        self.assertEqual(idx, [])

    def test_edge_fill_requires_finite_flag_free_waveform_support(self):
        segs = [(0., 1., "unknown", "recording_edge"), (1., 10., "af", None)]
        out, idx = iv.fill_outer_edges_strict(segs, 2., 0., 10., 0., 10., (False, True))
        self.assertEqual(out, segs)
        self.assertEqual(idx, [])

    def test_record_end_inside_tail_is_split(self):
        out = iv.partition_with_reasons([1., 2.], ["af", "af"], 10., 3., 5.)
        self.assertEqual(out[-2:], [(2., 5., "unknown", "recording_edge"),
                                    (5., 10., "unknown", "out_of_record")])

    def test_decreasing_unsigned_sample_indices_rejected(self):
        with self.assertRaises(ValueError):
            iv.sample_indices_to_seconds(np.array([5, 3], dtype=np.uint64), 500, 0)

    def test_history_missing_partition_is_not_eligible(self):
        self.assertEqual(iv.history_exclusion_reason([(0, 4, "af", None), (6, 10, "nonaf", None)], 10), "unknown_history")

    def test_history_ignores_invalid_future_timestamps(self):
        times = np.array([0., 1., 2., 3., 4., 10.])
        labels = np.array(["nonaf", "af", "af", "nonaf", "nonaf", "af"], dtype=object)
        base = iv.history_partition_from_beats(times[:5], labels[:5], 5.0, 3.0, 20.0, history_count=5)
        # corrupt the future: duplicate and non-monotonic timestamps after the landmark, invalid labels
        bad_times = np.array([0., 1., 2., 3., 4., 1., np.nan, 7.])
        bad_labels = np.array(["nonaf", "af", "af", "nonaf", "nonaf", "zzz", None, "af"], dtype=object)
        mutated = iv.history_partition_from_beats(bad_times, bad_labels, 5.0, 3.0, 20.0, history_count=5)
        self.assertEqual(base, mutated)
        with self.assertRaises(ValueError):
            iv.check_record_integrity(bad_times, bad_labels, 20.0)

    def test_unknown_reasons_preserved(self):
        times = [1.0, 2.0, 9.0, 10.0]
        labels = ["af", "zzz", "nonaf", "nonaf"]
        out = iv.partition_with_reasons(times, labels, 10.0, 3.0, 10.0)
        reasons = [r for *_, s, r in out if s == "unknown"]
        self.assertEqual(reasons, ["recording_edge", "invalid_annotation", "invalid_annotation"])
        self.assertIn("invalid_annotation", reasons)
        self.assertIn("recording_edge", reasons)

    def test_out_of_record_is_unknown(self):
        out = iv.partition_with_reasons([0.0, 5.0], ["af", "af"], 10.0, 6.0, 5.0)
        self.assertEqual(out[-1][2:], ("unknown", "out_of_record"))
        self.assertEqual(out[-1][:2], (5.0, 10.0))

    def test_no_beats_and_short_record_conserves_window(self):
        out = iv.partition_with_reasons([], [], 10., 3., 5.)
        self.assertEqual(out, [(0., 5., "unknown", "recording_edge"),
                               (5., 10., "unknown", "out_of_record")])

    def test_first_beat_after_window_does_not_extend_partition(self):
        out = iv.partition_with_reasons([8., 9.], ["af", "af"], 5., 3., 10.)
        self.assertEqual(out, [(0., 5., "unknown", "recording_edge")])

    def test_96_hour_record_end_and_one_sample_short(self):
        horizon = 96 * 3600.
        one_sample = 1 / 500.
        exact = iv.partition_with_reasons([0., 1.], ['af', 'af'], horizon, 3., horizon)
        self.assertEqual(exact[-1], (1., horizon, 'unknown', 'recording_edge'))
        short = iv.partition_with_reasons([0., 1.], ['af', 'af'], horizon, 3., horizon - one_sample)
        self.assertEqual(short[-1], (horizon - one_sample, horizon, 'unknown', 'out_of_record'))

    def test_exclusion_reasons(self):
        self.assertEqual(iv.history_exclusion_reason([(0, 10, "nonaf", None)], 10), "zero_af")
        self.assertEqual(iv.history_exclusion_reason([(0, 10, "af", None)], 10), "continuous_af")
        self.assertEqual(iv.history_exclusion_reason([(0, 5, "af", None), (5, 10, "unknown", "quality_rejection")], 10), "unknown_history")
        self.assertIsNone(iv.history_exclusion_reason([(0, 5, "af", None), (5, 10, "nonaf", None)], 10))

    def test_duration_conservation_independent_sum(self):
        out = iv.partition_with_reasons([1.0, 2.0, 2.5, 9.0, 10.0], ["af", "nonaf", "af", "af", "af"], 10.0, 3.0, 10.0)
        total = sum(b - a for a, b, _, _ in out)
        self.assertAlmostEqual(total, 10.0)
        for (a0, b0, *_), (a1, b1, *_) in zip(out, out[1:]):
            self.assertEqual(b0, a1)  # no overlap, no gap, no compression

    def test_overlay_sweep_handles_unsorted_overlapping_exclusions(self):
        intervals = [(0., 1., 'af'), (1., 2., 'nonaf'), (2., 3., 'af')]
        exclusions = [(1.8, 2.4), (.4, 1.4), (1.2, 2.)]
        out = iv.apply_unknown_intervals(intervals, exclusions)
        self.assertEqual(out, [(0., .4, 'af'), (.4, 1., 'unknown'),
                               (1., 2., 'unknown'), (2., 2.4, 'unknown'), (2.4, 3., 'af')])

    def test_overlay_matches_independent_grid(self):
        rng = np.random.default_rng(501)
        intervals = [(float(i), float(i + 1), 'af' if i % 2 else 'nonaf') for i in range(80)]
        exclusions = [(float(x / 10), float((x + w) / 10))
                      for x, w in zip(rng.integers(0, 790, 90), rng.integers(1, 30, 90))]
        out = iv.apply_unknown_intervals(intervals, exclusions)
        for point in np.arange(.05, 80, .1):
            expected = 'unknown' if any(a <= point < b for a, b in exclusions) else ('af' if int(point) % 2 else 'nonaf')
            self.assertEqual(next(s for a, b, s in out if a <= point < b), expected)

    def test_zero_eligible_population_does_not_crash(self):
        rep = gate.feasibility([], [], [], [], CFG)
        self.assertEqual(rep["n"], 0)
        self.assertFalse(rep["primary_eligible"])
        self.assertEqual(rep["reason"], "zero_eligible_patients")


if __name__ == "__main__":
    unittest.main()
