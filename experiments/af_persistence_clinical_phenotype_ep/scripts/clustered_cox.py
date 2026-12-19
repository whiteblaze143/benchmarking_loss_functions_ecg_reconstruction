"""Cohort-stratified Efron Cox sandwich using patient-level score sums."""
import numpy as np


def efron_cluster_scores(x, time, event, strata, patient, beta):
    """Differentiate the Efron score with respect to each patient's case weight."""
    patients, cluster = np.unique(patient, return_inverse=True)
    scores = np.zeros((len(patients), x.shape[1]))
    for stratum in np.unique(strata):
        select = strata == stratum
        xs, ts, es, cs = x[select], time[select], event[select], cluster[select]
        linear = xs @ beta
        risk_score = np.exp(linear - linear.max())
        for failure_time in np.unique(ts[es]):
            risk = ts >= failure_time
            tied = es & (ts == failure_time)
            deaths = tied.sum()
            np.add.at(scores, cs[tied], xs[tied])
            for fraction in np.arange(deaths) / deaths:
                adjusted_risk = risk_score[risk] * (1 - fraction * tied[risk])
                probability = adjusted_risk / adjusted_risk.sum()
                mean = probability @ xs[risk]
                np.add.at(scores, cs[tied], -mean / deaths)
                np.add.at(scores, cs[risk], -probability[:, None] * (xs[risk] - mean))
    return scores


def cluster_covariance(x, time, event, strata, patient, beta, bread):
    scores = efron_cluster_scores(x, time, event, strata, patient, beta)
    influence = scores @ bread.T
    return influence.T @ influence
