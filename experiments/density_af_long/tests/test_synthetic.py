import importlib.util
import unittest
from pathlib import Path

import numpy as np

file = Path(__file__).resolve().parents[1] / "scripts/01_build_intervals.py"
spec = importlib.util.spec_from_file_location("intervals", file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def grid_oracle(binary):
    """Enumerate every grid-aligned window using independent binary occupancy."""
    n = len(binary)
    occupancy = np.r_[0, np.cumsum(binary)]
    total = occupancy[-1]
    if total in (0, n):
        return None
    max_occupancy = np.array([
        np.max(occupancy[length:] - occupancy[:-length])
        for length in range(1, n + 1)
    ])
    fractions = np.linspace(0, 1, 10001)
    required = fractions * total
    minimum = np.searchsorted(max_occupancy, required, side="left") + 1
    minimum[0] = 0
    f = minimum / n
    return 2 * np.trapezoid(abs(f - fractions), fractions) / (1 - total / n)


class SyntheticTests(unittest.TestCase):
    def test_partition_rejects_disorder(self):
        with self.assertRaises(ValueError):
            module.partition_from_beats([1, 1], ["af", "af"], 10, 3)

    def test_unknown_and_landmark(self):
        intervals = [(0, 5, "nonaf"), (5, 15, "af"), (15, 20, "unknown")]
        self.assertEqual(module.history_features(intervals, 10),
                         module.history_features(intervals[:2] + [(15, 20, "nonaf")], 10))
        self.assertIsNone(module.history_features(intervals, 20))

    def test_density_against_independent_grid(self):
        binary = np.repeat(np.r_[np.zeros(20), np.ones(10), np.zeros(20), np.ones(10), np.zeros(20)], 100)
        intervals = [(0,20,"nonaf"), (20,30,"af"), (30,50,"nonaf"),
                     (50,60,"af"), (60,80,"nonaf")]
        exact = module.history_features(intervals, 80)["density"]
        self.assertLess(abs(exact-grid_oracle(binary)), .001)

    def test_density_oracle_near_saturation_and_tiny(self):
        # Multirun histories at B~0.95 (near-saturated) and B~0.02 (tiny). Oracle discretisation error
        # scales with grid spacing/(1-B) and converges ~linearly (0.021, 0.0022, 0.0002 at 1x/10x/100x),
        # so the oracle is evaluated at 100 cells per unit.
        scale = 100
        cases = {
            "near_saturated": [(0, 100, 1), (100, 110, 0), (110, 600, 1), (600, 620, 0), (620, 1000, 1)],
            "tiny": [(0, 300, 0), (300, 310, 1), (310, 800, 0), (800, 810, 1), (810, 1000, 0)],
        }
        for name, spans in cases.items():
            binary = np.concatenate([np.full((b - a) * scale, s) for a, b, s in spans])
            intervals = [(float(a), float(b), "af" if s else "nonaf") for a, b, s in spans]
            exact = module.history_features(intervals, 1000.0)["density"]
            self.assertLess(abs(exact - grid_oracle(binary)), 1e-3, name)

    def test_density_invariance(self):
        base = [(0, 20, "nonaf"), (20, 30, "af"), (30, 50, "nonaf"),
                (50, 60, "af"), (60, 80, "nonaf")]
        reference = module.history_features(base, 80)["density"]
        reversed_history = [(80-b, 80-a, state) for a, b, state in reversed(base)]
        scaled_history = [(7*a, 7*b, state) for a, b, state in base]
        split_history = [(0,20,"nonaf"), (20,25,"af"), (25,30,"af"),
                         (30,50,"nonaf"), (50,60,"af"), (60,80,"nonaf")]
        self.assertAlmostEqual(reference, module.history_features(reversed_history, 80)["density"], places=8)
        self.assertAlmostEqual(reference, module.history_features(scaled_history, 560)["density"], places=8)
        self.assertAlmostEqual(reference, module.history_features(split_history, 80)["density"], places=8)

    def test_undefined_and_gap(self):
        self.assertIsNone(module.history_features([(0, 10, "af")], 10))
        self.assertIsNone(module.history_features([(0, 10, "nonaf")], 10))
        intervals = module.partition_from_beats([0, 1, 5, 6], ["af"] * 4, 6, 3)
        self.assertEqual(intervals[1], (1, 5, "unknown"))
        self.assertIsNone(module.history_features(intervals, 6))

    def test_near_occupancy_analytic(self):
        for occupied in (.001, .999):
            spans = [(0, occupied, "af"), (occupied, 1, "nonaf")]
            self.assertAlmostEqual(module.history_features(spans, 1)["density"], 1, places=8)

    def test_landmark_future_mutation(self):
        times = np.array([0., 1., 2., 3., 4., 5., 6.])
        labels = np.array(["nonaf", "nonaf", "af", "af", "af", "nonaf", "af"])
        original = module.history_partition_from_beats(times, labels, 4.5, 3, 7, history_count=5)
        changed = module.history_partition_from_beats([0, 1, 2, 3, 4, 999], list(labels[:5]) + ["af"], 4.5, 3, 7, history_count=5)
        self.assertEqual(original, changed)
        self.assertEqual(original[-1][2], 'unknown')
        exactly = module.history_partition_from_beats(times, labels, 4, 3, 7, history_count=4)
        self.assertEqual(exactly[-1][2], 'unknown')

    def test_edge_tolerance(self):
        spans = [(0, 2, "unknown", "recording_edge"), (2, 5, "af", None),
                 (5, 7.001, "unknown", "recording_edge")]
        result, marked = module.fill_outer_edges_strict(spans, 2., 0, 7.001, 0, 7.001, (True, True))
        self.assertEqual(marked, [0])
        self.assertEqual(result[-1][2], "unknown")
        untouched, marked = module.fill_outer_edges_strict(spans, 2., 0, 7.001, 0, 7.001, (False, True))
        self.assertEqual(untouched, spans)
        self.assertEqual(marked, [])

    def test_single_episode(self):
        a = module.history_features([(0, 2, "nonaf"), (2, 5, "af"), (5, 10, "nonaf")], 10)
        self.assertAlmostEqual(a["density"], 1, places=8)

    def test_translation_and_equal_burden_fragmentation(self):
        def from_runs(runs):
            spans = []
            cursor = 0
            for a, b in runs:
                if a > cursor:
                    spans.append((cursor, a, 'nonaf'))
                spans.append((a, b, 'af'))
                cursor = b
            if cursor < 100:
                spans.append((cursor, 100, 'nonaf'))
            return module.history_features(spans, 100)['density']
        base = from_runs([(10, 20), (30, 40)])
        translated = from_runs([(35, 45), (55, 65)])
        dispersed = from_runs([(10, 20), (70, 80)])
        self.assertAlmostEqual(base, translated, places=8)
        self.assertGreater(base, dispersed)


if __name__ == "__main__":
    unittest.main()

class RegressionTests(unittest.TestCase):
    def test_hc3_and_bounds(self):
        import itertools
        import statsmodels.api as sm
        script = file.parent / "03_primary_association.py"
        source = importlib.util.spec_from_file_location("primary", script)
        primary = importlib.util.module_from_spec(source)
        source.loader.exec_module(primary)
        rng = np.random.default_rng(10)
        design = np.column_stack((np.ones(8), rng.normal(size=(8, 3))))
        y = design @ np.array([20., 2., -3., 5.]) + rng.normal(size=8)
        coef, se, ci = primary.hc3(y, design)
        reference = sm.OLS(y, design).fit().get_robustcov_results(cov_type="HC3", use_t=True)
        np.testing.assert_allclose(coef, reference.params, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(se, reference.bse, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ci, reference.conf_int(), rtol=1e-10, atol=1e-10)
        low, high = y-2, y+3
        candidates = [np.linalg.lstsq(design, np.where(bits, high, low), rcond=None)[0][-1]
                      for bits in itertools.product([False, True], repeat=8)]
        np.testing.assert_allclose(primary.coefficient_bounds(design, low, high),
                                   [min(candidates), max(candidates)], atol=1e-10)

    def test_rank_failure(self):
        script = file.parent / "03_primary_association.py"
        source = importlib.util.spec_from_file_location("primary", script)
        primary = importlib.util.module_from_spec(source)
        source.loader.exec_module(primary)
        with self.assertRaises(ValueError):
            primary.hc3(np.arange(10), np.ones((10, 2)))

class PredictionTests(unittest.TestCase):
    def test_held_out_mutation_and_grouped_duplicates(self):
        script = file.parent / "05_secondary_prediction.py"
        source = importlib.util.spec_from_file_location("prediction", script)
        prediction = importlib.util.module_from_spec(source)
        source.loader.exec_module(prediction)
        rng = np.random.default_rng(124)
        X = np.column_stack((np.ones(30), rng.normal(size=(30, 2))))
        y = rng.uniform(0, 100, 30)
        ids = np.arange(30)
        baseline = prediction.lopo(X, y, ids, clip=False)
        changed = y.copy()
        changed[7] = 10000
        self.assertAlmostEqual(baseline[7], prediction.lopo(X, changed, ids, clip=False)[7])
        X_dup, y_dup, id_dup = np.repeat(X, 2, axis=0), np.repeat(y, 2), np.repeat(ids, 2)
        y_dup[id_dup == 7] = [-500, 500]
        np.testing.assert_allclose(prediction.predict_fold(X_dup, y_dup, id_dup, 7),
                                   [baseline[7], baseline[7]], atol=1e-10)
        result1 = prediction.grouped_bootstrap_delta(X[:, :2], X, y, ids, 30, 11)
        result2 = prediction.grouped_bootstrap_delta(X[:, :2], X, y, ids, 30, 11)
        np.testing.assert_allclose(result1[0], result2[0])
        self.assertEqual(result1[1], result2[1])

class WildBootstrapTests(unittest.TestCase):
    def test_fixed_rademacher_draws(self):
        import statsmodels.api as sm
        script = file.parent / "03_primary_association.py"
        source = importlib.util.spec_from_file_location("primary_wild", script)
        primary = importlib.util.module_from_spec(source)
        source.loader.exec_module(primary)
        rng = np.random.default_rng(42)
        X = np.column_stack((np.ones(24), rng.normal(size=(24, 3))))
        y = 50 + X[:, 1:] @ np.array([2., 4., -3.]) + rng.normal(size=24)
        draws, seed = 31, 34
        observed = sm.OLS(y, X).fit().get_robustcov_results(cov_type="HC3", use_t=True)
        restricted = sm.OLS(y, X[:, :-1]).fit()
        h = restricted.get_influence().hat_matrix_diag
        scaled = restricted.resid / (1-h)
        generator = np.random.default_rng(seed)
        exceed = 0
        for _ in range(draws):
            response = restricted.fittedvalues + scaled * generator.choice([-1., 1.], len(y))
            fit = sm.OLS(response, X).fit().get_robustcov_results(cov_type="HC3", use_t=True)
            exceed += abs(fit.tvalues[-1]) >= abs(observed.tvalues[-1])
        expected = (1 + exceed) / (1 + draws)
        actual, failed = primary.restricted_wild_pvalue(y, X, draws, seed)
        self.assertEqual(failed, 0)
        self.assertEqual(actual, expected)

class CoverageTests(unittest.TestCase):
    def test_waveform_quality_mask_and_future_mutation(self):
        intervals = [(0, 4, "nonaf"), (4, 12, "af")]
        masked = module.apply_unknown_intervals(intervals, [(5, 6), (11, 12)])
        self.assertEqual(masked, [(0, 4, "nonaf"), (4, 5, "af"), (5, 6, "unknown"),
                                  (6, 11, "af"), (11, 12, "unknown")])
        self.assertIsNone(module.history_features(masked, 10))
        before = module.history_features(module.apply_unknown_intervals(intervals, [(11, 12)]), 10)
        after = module.history_features(module.apply_unknown_intervals(intervals, [(10.5, 11.5)]), 10)
        self.assertEqual(before, after)

    def test_index_origin_and_half_open_boundaries(self):
        np.testing.assert_array_equal(module.sample_indices_to_seconds([1, 501, 1001], 500, 1), [0, 1, 2])
        np.testing.assert_array_equal(module.sample_indices_to_seconds([0, 500, 1000], 500, 0), [0, 1, 2])
        with self.assertRaises(ValueError):
            module.sample_indices_to_seconds([1, 1], 500, 1)
        exact_end = module.history_features([(0, 4, "af"), (4, 8, "nonaf")], 8)
        self.assertEqual(exact_end["landmark_af"], 0)
        pre_boundary = module.history_features([(0, 4, "af"), (4, 8, "nonaf")], 4)
        self.assertIsNone(pre_boundary)

class FeasibilityTests(unittest.TestCase):
    def test_gates_and_outcome_blindness(self):
        import yaml
        path = file.parent / "02_build_blinded_manifest.py"
        source = importlib.util.spec_from_file_location("gate", path)
        gate = importlib.util.module_from_spec(source)
        source.loader.exec_module(gate)
        cfg = yaml.safe_load((file.parents[1] / "frozen_config.yaml").read_text())
        rng = np.random.default_rng(7)
        ids = np.arange(30)
        B = rng.uniform(.1, .9, 30)
        S = np.tile([0, 1], 15)
        D = rng.uniform(.2, .9, 30)
        result = gate.feasibility(ids, B, S, D, cfg)
        self.assertTrue(result["primary_eligible"])
        self.assertFalse(gate.feasibility(ids[:19], B[:19], S[:19], D[:19], cfg)["checks"]["patients"])
        self.assertFalse(gate.feasibility(ids, B, S, .3 + .5 * B, cfg)["checks"]["rank"])
        self.assertFalse(gate.feasibility(ids, B, np.zeros(30), D, cfg)["checks"]["state_counts"])
        with self.assertRaises(ValueError):
            gate.feasibility(np.zeros(30), B, S, D, cfg)


class FeatureTests(unittest.TestCase):
    def test_clipped_history_and_state_age(self):
        intervals = [(0, 2, "nonaf"), (2, 4, "af"), (4, 8, "af"), (8, 11, "nonaf")]
        result = module.history_features(intervals, 6)
        self.assertEqual(result["runs"], 1)
        self.assertEqual(result["longest_af_seconds"], 4)
        self.assertEqual(result["state_age_seconds"], 4)
        self.assertEqual(result["landmark_af"], 1)
        after_stop = module.history_features(intervals, 9)
        self.assertEqual(after_stop["state_age_seconds"], 1)
        self.assertEqual(after_stop["landmark_af"], 0)

class OutcomeCoverageTests(unittest.TestCase):
    def test_fixed_windows_bounds_and_partition(self):
        intervals = [(0, 5, "af"), (5, 10, "nonaf"), (10, 15, "unknown"), (15, 20, "af")]
        history = module.window_coverage(intervals, 0, 10)
        future = module.window_coverage(intervals, 10, 20)
        self.assertEqual(history, {"af": 5., "nonaf": 5., "unknown": 0.})
        self.assertEqual(future, {"af": 5., "nonaf": 0., "unknown": 5.})
        np.testing.assert_allclose(module.outcome_bounds(future), [50, 100])
        with self.assertRaises(ValueError):
            module.window_coverage(intervals, 10, 20.001)
        with self.assertRaises(ValueError):
            module.window_coverage([(0, 4, "af"), (5, 10, "nonaf")], 0, 10)

class SensitivityModelTests(unittest.TestCase):
    def test_fixed_design_and_fractional_endpoints(self):
        script = file.parent / "04_sensitivities_and_bounds.py"
        spec = importlib.util.spec_from_file_location("sensitivity", script)
        sensitivity = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sensitivity)
        rng = np.random.default_rng(149)
        n = 40
        B = rng.uniform(.1, .9, n)
        S = rng.binomial(1, .5, n)
        D = rng.uniform(.2, 1, n)
        designs = sensitivity.fixed_design(B, S, D, rng.integers(1, 8, n),
                                           rng.uniform(0, 10000, n), rng.uniform(0, 10000, n))
        self.assertEqual([designs[k].shape[1] for k in ("A0", "A1", "A2", "A3", "A4")],
                         [3, 4, 5, 6, 6])
        self.assertAlmostEqual(np.mean(designs["A2"][:, -1]), np.var(B))
        y = rng.uniform(0, 1, n)
        y[:2] = [0, 1]
        self.assertTrue(np.isfinite(sensitivity.fractional_average_derivative(y, designs["A1"])))
        with self.assertRaises(ValueError):
            sensitivity.fractional_average_derivative(np.repeat(2., n), designs["A1"])
