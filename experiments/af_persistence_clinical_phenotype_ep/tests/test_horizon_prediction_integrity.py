import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from replay_predictive_uncertainty import parent


def sample():
    return pd.DataFrame({'remaining_sec': [100., 250., 400., 650., 1000., 1400.],
                         'terminated': [1, 1, 1, 1, 0, 1],
                         'f4_n_prior_term_60m': [0, 1, 0, 2, 1, 2],
                         'f4_n_prior_resolved_60m': [0, 1, 1, 3, 2, 4]})


@pytest.mark.parametrize('horizon', [300, 900])
def test_horizon_bins_and_test_outcome_isolation(horizon):
    train, test = sample(), sample().iloc[:3].copy()
    state = parent.fit_model_state('M03_RegDiscreteLogit', train, ['eb_prior_prob_60m'],
                                   seed=2026, device='cpu', horizon=horizon)
    first, _ = parent.predict_model_state(state, test)
    test['remaining_sec'] = [1., 99999., 7.]
    test['terminated'] = 1 - test['terminated']
    second, _ = parent.predict_model_state(state, test)
    np.testing.assert_allclose(first, second, atol=0, rtol=0)
    assert state['horizon'] == horizon
    assert state['bins'][-1] == horizon
    assert len(state['bins']) == horizon // 300 + 1
    assert np.all((first >= 0) & (first <= 1))
