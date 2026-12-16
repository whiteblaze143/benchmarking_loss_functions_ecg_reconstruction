import sys
from pathlib import Path

import numpy as np
from scipy.optimize._numdiff import approx_derivative

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clustered_cox import cluster_covariance, efron_cluster_scores


def test_cluster_scores_match_weight_perturbations_with_ties_and_strata():
    x = np.array([[0, 1], [2, 0], [0, 3], [1, 2], [1, 0], [3, 1], [0, 2]])
    time = np.array([1, 1, 2, 3, 1, 2, 3])
    event = np.array([True, True, False, True, False, True, False])
    strata = np.array([0, 0, 0, 0, 1, 1, 1])
    patient = np.array([0, 1, 0, 2, 3, 3, 4])
    beta = np.array([0.1, -0.3])

    def weighted_loglik(b, weights):
        risk = np.exp(x @ b) * weights[patient]
        value = 0.0
        for s in np.unique(strata):
            for t in np.unique(time[(strata == s) & event]):
                failures = (strata == s) & event & (time == t)
                at_risk = (strata == s) & (time >= t)
                fractions = np.arange(failures.sum()) / failures.sum()
                value += np.dot(weights[patient[failures]], x[failures] @ b)
                value -= (weights[patient[failures]].mean()
                          * np.log(risk[at_risk].sum() - fractions * risk[failures].sum()).sum())
        return value

    independent = approx_derivative(
        lambda w: approx_derivative(lambda b: weighted_loglik(b, w), beta, abs_step=1e-4),
        np.ones(5), abs_step=1e-4,
    ).T
    score = efron_cluster_scores(x, time, event, strata, patient, beta)
    np.testing.assert_allclose(score, independent, atol=1e-7)
    bread = np.array([[0.7, 0.1], [0.1, 0.8]])
    covariance = cluster_covariance(x, time, event, strata, patient, beta, bread)
    contrast = np.array([1, -1])
    np.testing.assert_allclose(contrast @ covariance @ contrast,
                               np.sum((independent @ bread @ contrast) ** 2), rtol=1e-7)
