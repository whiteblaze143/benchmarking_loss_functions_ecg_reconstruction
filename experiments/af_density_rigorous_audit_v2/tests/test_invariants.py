import numpy as np
import pandas as pd

from af_audit.metrics import (
    apply_symmetric_min_af_duration,
    build_causal_prior_termination_history,
    charitos_density_and_aggregation_exact,
    compute_dual_clock_binary_outcomes,
    compute_ipcw_binary,
    find_frozen_sustained_termination,
    merge_short_non_af_gaps_whole_trajectory,
    recency_weighted_af_exposure,
)


def test_charitos_boundary_split_abs_value_and_recency_invariance():
    T = 21600.0
    r_early = charitos_density_and_aggregation_exact([(100.0, 3700.0)], T)
    r_late = charitos_density_and_aggregation_exact([(17900.0, 21500.0)], T)
    assert np.isclose(r_early["density"], 1.0) and np.isclose(r_late["density"], 1.0)
    assert np.isclose(r_early["burden"], r_late["burden"])
    assert recency_weighted_af_exposure([(17900.0, 21500.0)], T, 3600.0) > 10.0 * recency_weighted_af_exposure(
        [(100.0, 3700.0)], T, 3600.0
    )

    r_split = charitos_density_and_aggregation_exact([(0.0, 1800.0), (19800.0, 21600.0)], T)
    assert np.isclose(r_split["density"], 0.5, atol=1e-6)
    assert r_split["density_signed_bug_check"] < r_split["density"]


def test_high_burden_500x_singularity_and_aggregation_invariance():
    T = 1.0
    B0 = 0.998
    for K in [2, 3, 5, 10]:
        g = (1.0 - B0) / K
        blk = B0 / K
        ivs0 = [(i * (blk + g), i * (blk + g) + blk) for i in range(K)]
        ivs1 = [(0.0, 1.0 - g)]
        r0 = charitos_density_and_aggregation_exact(ivs0, T)
        r1 = charitos_density_and_aggregation_exact(ivs1, T)
        amp = abs((r1["density"] - r0["density"]) / (r1["burden"] - r0["burden"]))
        assert np.isclose(amp, 1.0 / (1.0 - B0), rtol=1e-4)
        assert np.isclose(r1["aggregation_G"], r0["aggregation_G"], atol=1e-12)


def test_unknown_non_bridging_and_sustained_termination_parity():
    traj = pd.DataFrame(
        [
            (0.0, 500.0, "AF"),
            (500.0, 515.0, "NON_AF"),
            (515.0, 900.0, "AF"),
            (900.0, 905.0, "UNKNOWN"),
            (905.0, 1200.0, "AF"),
            (1200.0, 1210.0, "NON_AF"),
            (1210.0, 1300.0, "UNKNOWN"),
        ],
        columns=["start_s", "end_s", "state"],
    )
    merged = merge_short_non_af_gaps_whole_trajectory(traj, tau_s=30.0)
    assert merged.iloc[0].tolist() == [0.0, 900.0, "AF"]
    assert merged.iloc[1].tolist() == [900.0, 905.0, "UNKNOWN"]

    f_censor = find_frozen_sustained_termination(traj, af_row_idx=4, tau_s=30.0)
    assert f_censor["terminated"] == 0 and f_censor["event_time_s"] == 1200.0

    filt = apply_symmetric_min_af_duration(traj, d_min_s=360.0)
    assert "UNKNOWN" in set(filt["state"])


def test_dual_clock_divergence():
    dc = compute_dual_clock_binary_outcomes(0.0, 3780.0, terminated=1, landmark_s=360.0, horizon_s=3600.0)
    assert dc["y_clock_A_onset"] == 0.0
    assert dc["y_clock_B_landmark"] == 1.0


def test_ipcw_unbiasedness_under_right_censoring():
    rng = np.random.default_rng(2026)
    n = 30000
    t_ev = rng.exponential(3600.0, size=n)
    t_ce = rng.exponential(7200.0, size=n)
    obs_t = np.minimum(t_ev, t_ce)
    obs_e = (t_ev <= t_ce).astype(int)
    y, w = compute_ipcw_binary(obs_t, obs_e, horizon_from_landmark=3600.0)
    valid = ~np.isnan(y)
    ipcw_rate = np.sum(w[valid] * y[valid]) / np.sum(w[valid])
    true_rate = 1.0 - np.exp(-1.0)
    assert abs(ipcw_rate - true_rate) < 0.008


def test_causal_prior_termination_zero_leakage():
    eps = pd.DataFrame(
        [
            {"onset_s": 100.0, "elapsed_s": 900.0, "terminated": 1, "confirm_complete_s": 1030.0},
            {"onset_s": 2000.0, "elapsed_s": 800.0, "terminated": 0, "confirm_complete_s": 2800.0},
            {"onset_s": 4000.0, "elapsed_s": 4500.0, "terminated": 1, "confirm_complete_s": 8530.0},
            {"onset_s": 9500.0, "elapsed_s": 400.0, "terminated": 1, "confirm_complete_s": 10400.0},
        ]
    )
    h = build_causal_prior_termination_history(eps, idx_onset_s=10000.0, landmark_s=360.0, horizon_cutoff_s=3600.0)
    assert h["n_prior_term"] == 1.0
    assert h["n_prior_nonterm"] == 1.0
    assert h["n_prior_resolved"] == 2.0
    assert h["last_resolved_outcome"] == 0.0
