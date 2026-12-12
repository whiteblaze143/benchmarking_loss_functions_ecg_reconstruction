import importlib.util
import unittest
import warnings
from unittest.mock import patch
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parents[1] / "scripts"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, S / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = load("gate2", "02_build_blinded_manifest.py")
primary = load("primary2", "03_primary_association.py")
sens = load("sens2", "04_sensitivities_and_bounds.py")
pred = load("pred2", "05_secondary_prediction.py")
CFG = dict(minimum_patients=20, minimum_per_landmark_state=5, minimum_density_range=.1,
           minimum_density_below_099=5, minimum_residual_density_sd=.05, maximum_leverage=.95,
           minimum_residual_df=16)


def design(n=30, seed=3):
    rng = np.random.default_rng(seed)
    B = rng.uniform(.1, .9, n)
    Sx = rng.binomial(1, B)
    D = np.clip(.5 + .2 * (B - .5) + rng.normal(0, .18, n), .05, 1)
    return B, Sx, D


class RegressionAndPredictionGaps(unittest.TestCase):
    def test_unit_leverage_fails_gate(self):
        B, Sx, D = design()
        # one patient is the only one with extreme density and burden => hat value near 1
        B = B.copy(); D = D.copy()
        B[0], D[0], Sx[0] = .89, 1.0, 1
        D[1:] = np.clip(D[1:], .05, .6)
        B[1:] = np.clip(B[1:], .1, .3)
        rep = gate.feasibility(np.arange(len(B)), B, Sx, D, dict(CFG, maximum_leverage=.5))
        self.assertFalse(rep["checks"]["leverage"])
        self.assertFalse(rep["primary_eligible"])

    def test_exact_unit_leverage_rejects_hc3(self):
        X = np.column_stack((np.ones(6), [1., 0., 0., 0., 0., 0.]))
        with self.assertRaisesRegex(ValueError, 'unit leverage'):
            primary.hc3(np.arange(6.), X)

    def test_density_coefficient_matches_independent_residualization_and_hours(self):
        B, Sx, D = design(n=60, seed=12)
        X = np.column_stack((np.ones(60), B, Sx, D / .1))
        noise = np.random.default_rng(13).normal(0, 2, 60)
        y = 25 + 10 * B + 3 * Sx + 5 * (D / .1) + noise
        coef, _, _ = primary.hc3(y, X)
        baseline = X[:, :-1]
        residual_d = X[:, -1] - baseline @ np.linalg.lstsq(baseline, X[:, -1], rcond=None)[0]
        residual_y = y - baseline @ np.linalg.lstsq(baseline, y, rcond=None)[0]
        self.assertAlmostEqual(coef[-1], residual_d @ residual_y / (residual_d @ residual_d))
        self.assertAlmostEqual(5 * 48 / 100, 2.4)

    def test_rank_failure_blocks_gate(self):
        B, Sx, D = design()
        rep = gate.feasibility(np.arange(len(B)), B, Sx, 0.5 * B + 0.1, CFG)  # D exactly collinear with B
        self.assertFalse(rep["checks"]["rank"] and rep["checks"]["residual_density_sd"])
        self.assertFalse(rep["primary_eligible"])

    def test_support_gates_each_trip(self):
        B, Sx, D = design(n=19)
        self.assertFalse(gate.feasibility(np.arange(19), B, Sx, D, CFG)["checks"]["patients"])
        B, Sx, D = design(n=30)
        Sx = np.zeros(30, dtype=int); Sx[:3] = 1
        self.assertFalse(gate.feasibility(np.arange(30), B, Sx, D, CFG)["checks"]["state_counts"])

    def test_fractional_separation_is_not_silently_reported(self):
        rng = np.random.default_rng(1)
        n = 30
        x = rng.normal(size=n)
        y = (x > 0).astype(float)  # perfect separation, endpoints 0 and 1
        X = np.column_stack((np.ones(n), x))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                value = sens.fractional_average_derivative(y, X)
            except Exception:
                return  # raising is the required behavior
        self.assertTrue(False, f"separation returned a value silently: {value}")

    def test_fractional_rejects_out_of_range_and_rank_deficiency(self):
        X = np.column_stack((np.ones(5), np.arange(5), 2 * np.arange(5)))
        with self.assertRaises(ValueError):
            sens.fractional_average_derivative(np.linspace(.1, .9, 5), X)
        with self.assertRaises(ValueError):
            sens.fractional_average_derivative(np.array([0, .5, 1.2, .3, .4]), np.column_stack((np.ones(5), np.arange(5))))

    def test_fractional_nonconvergence_is_not_estimable(self):
        class Unconverged:
            converged = False
            params = np.zeros(2)
        X = np.column_stack((np.ones(5), np.arange(5)))
        with patch.object(sens.sm.GLM, 'fit', return_value=Unconverged()):
            with self.assertRaisesRegex(ValueError, 'did not converge'):
                sens.fractional_average_derivative(np.linspace(.1, .9, 5), X)

    def test_sensitivity_design_rejects_nonfinite_burden_and_fractional_outcome(self):
        with self.assertRaises(ValueError):
            sens.fixed_design([.2, np.nan], [0, 1], [.5, .5], [1, 1], [0, 0], [1, 1])
        X = np.column_stack((np.ones(5), np.arange(5)))
        with self.assertRaises(ValueError):
            sens.fractional_average_derivative([.1, .2, np.nan, .4, .5], X)

    def test_nonfinite_prediction_data_fail_without_dropping_patient(self):
        X = np.column_stack((np.ones(4), np.arange(4)))
        with self.assertRaises(ValueError):
            pred.lopo(X, [1., 2., np.nan, 4.], np.arange(4))

    def test_carry_forward_is_exact_percent(self):
        np.testing.assert_array_equal(pred.carry_forward([0., .25, 1.]), [0., 25., 100.])
        with self.assertRaises(ValueError):
            pred.carry_forward([.5, np.nan])

    def test_prediction_requires_25_patients(self):
        X = np.column_stack((np.ones(24), np.arange(24)))
        with self.assertRaisesRegex(ValueError, '25'):
            pred.lopo(X, np.arange(24), np.arange(24))

    def test_failed_fold_does_not_drop_patient(self):
        # The only nonzero value disappears when patient zero is held out.
        X = np.column_stack((np.ones(25), np.r_[1., np.zeros(24)]))
        with self.assertRaisesRegex(ValueError, 'rank-deficient'):
            pred.lopo(X, np.arange(25.), np.arange(25))

    def test_bootstrap_rejects_mismatched_or_nonfinite_paired_inputs(self):
        X = np.column_stack((np.ones(25), np.arange(25)))
        ids = np.arange(25)
        with self.assertRaisesRegex(ValueError, 'same patient rows'):
            pred.grouped_bootstrap_delta(X, X[:-1], np.arange(25), ids, 10, 7)
        y = np.arange(25, dtype=float)
        y[4] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            pred.grouped_bootstrap_delta(X, X, y, ids, 10, 7)

    def test_paired_predictions_share_patients_and_are_deterministic(self):
        B, Sx, D = design(n=25)
        y = 30 + 20 * B + 5 * Sx + np.random.default_rng(4).normal(0, 5, 25)
        ids = np.array([f"p{i}" for i in range(25)])
        X1 = np.column_stack((np.ones(25), B, Sx))
        X2 = np.column_stack((X1, D / .1))
        a1, a2 = pred.lopo(X1, y, ids), pred.lopo(X2, y, ids)
        self.assertEqual(a1.shape, a2.shape)
        self.assertEqual(len(a1), 25)
        np.testing.assert_array_equal(a1, pred.lopo(X1, y, ids))
        ci1 = pred.grouped_bootstrap_delta(X1, X2, y, ids, 25, 7)
        ci2 = pred.grouped_bootstrap_delta(X1, X2, y, ids, 25, 7)
        np.testing.assert_array_equal(ci1[0], ci2[0])
        self.assertEqual(ci1[1], ci2[1])

    def test_prediction_clipping_does_not_touch_association_inference(self):
        rng = np.random.default_rng(9)
        n = 25
        X = np.column_stack((np.ones(n), rng.uniform(0, 1, n), rng.binomial(1, .5, n)))
        y = np.r_[np.full(5, 99.0), np.full(5, 1.0), rng.uniform(0, 100, n - 10)]
        ids = np.arange(n).astype(str)
        raw, clipped = pred.lopo(X, y, ids, clip=False), pred.lopo(X, y, ids, clip=True)
        np.testing.assert_array_equal(clipped, np.clip(raw, 0, 100))
        before = primary.hc3(y, X)
        pred.lopo(X, y, ids, clip=True)
        after = primary.hc3(y, X)
        np.testing.assert_array_equal(before[0], after[0])  # coefficients identical; hc3 never clips fitted values


if __name__ == "__main__":
    unittest.main()
