import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "experiments/af_termination_survival_benchmark"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(BENCH / rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_discrete_time_bin_boundaries():
    m03 = _load_mod("m03", "scripts/03_predictive_benchmark.py")
    bins = m03.BINS
    X = np.array([[1.0, -0.5]], dtype=float)

    # Event at every exact bin boundary 300, 600, ..., 3600 -> must land in bin (k - 1) with y=1
    for k in range(1, 13):
        t_val = float(k * 300.0)
        xp, tp, yp, _ = m03.build_person_period(np.array([t_val]), np.array([1]), X, bins)
        assert len(yp) == k, f"Expected {k} rows at t={t_val}, got {len(yp)}"
        assert np.array_equal(yp[:-1], np.zeros(k - 1, dtype=int))
        assert yp[-1] == 1
        assert np.isclose(tp[-1], (k - 1) / 12.0)

    # Event strictly inside bin and strictly after horizon (4000s)
    _, _, yp_mid, _ = m03.build_person_period(np.array([750.0]), np.array([1]), X, bins)
    assert list(yp_mid) == [0, 0, 1]
    _, _, yp_post, _ = m03.build_person_period(np.array([4000.0]), np.array([1]), X, bins)
    assert len(yp_post) == 12 and np.all(yp_post == 0)

    # Censored at horizon boundary 3600s -> 12 bins all y=0; inside bin -> censored before bin end excluded
    _, _, yp_c3600, _ = m03.build_person_period(np.array([3600.0]), np.array([0]), X, bins)
    assert len(yp_c3600) == 12 and np.all(yp_c3600 == 0)
    _, _, yp_c150, _ = m03.build_person_period(np.array([150.0]), np.array([0]), X, bins)
    assert len(yp_c150) == 0
    _, _, yp_c450, _ = m03.build_person_period(np.array([450.0]), np.array([0]), X, bins)
    assert list(yp_c450) == [0]


def test_zero_lookahead_f0_to_f3_invariance():
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    cand = man[(man["w6h_runs"] >= 2) & (man["w6h_density"].notna())].iloc[0]
    sub_ri = ri[(ri["cohort"] == cand["cohort"]) & (ri["record"] == cand["record"])].sort_values("start_sec").reset_index(drop=True)
    t0 = float(cand["onset_sec"])
    w_lo = t0 - 21600.0

    def extract_f0_f3(intervals_df: pd.DataFrame):
        af_ivs = []
        avail_sec = 0.0
        for _, r in intervals_df.iterrows():
            s = max(float(r["start_sec"]), w_lo)
            e = min(float(r["end_sec"]), t0)
            if e <= s:
                continue
            if r["rhythm"] != "unknown":
                avail_sec += (e - s)
            if r["rhythm"] == "AF":
                af_ivs.append((s - w_lo, e - w_lo))
        # Merge contiguous AF intervals (zero gap) matching g0 definition
        merged = []
        for s, e in sorted(af_ivs):
            if merged and abs(s - merged[-1][1]) < 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        af_sec = sum(e - s for s, e in merged)
        burden = af_sec / 21600.0
        dens = exact_density(merged, 21600.0)
        longest_share = max(e - s for s, e in merged) / af_sec
        return {
            "f0_avail_hist_sec": avail_sec,
            "w6h_burden": burden,
            "w6h_density": dens,
            "w6h_runs": len(merged),
            "w6h_longest_share": longest_share,
        }

    orig_feats = extract_f0_f3(sub_ri)
    assert np.isclose(orig_feats["f0_avail_hist_sec"], float(cand["f0_avail_hist_sec"]), atol=1e-6)
    assert np.isclose(orig_feats["w6h_burden"], float(cand["w6h_burden"]), atol=1e-6)
    assert np.isclose(orig_feats["w6h_density"], float(cand["w6h_density"]), atol=1e-6)
    assert orig_feats["w6h_runs"] == int(cand["w6h_runs"])
    assert np.isclose(orig_feats["w6h_longest_share"], float(cand["w6h_longest_share"]), atol=1e-6)

    # Mutate all intervals starting at or after t0 (after episode onset / landmark)
    mut_ri = sub_ri.copy()
    post_mask = mut_ri["start_sec"] >= t0
    mut_ri.loc[post_mask, "rhythm"] = np.where(mut_ri.loc[post_mask, "rhythm"] == "AF", "nonAF", "AF")
    mut_ri.loc[post_mask, "end_sec"] = mut_ri.loc[post_mask, "end_sec"] + 500.0
    mut_feats = extract_f0_f3(mut_ri)
    for k in orig_feats:
        assert np.isclose(orig_feats[k], mut_feats[k], atol=1e-12)


def test_zero_lookahead_f4_f5_and_unresolved_boundary():
    m01 = _load_mod("m01", "scripts/01_build_manifest_and_features.py")
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    vc = man.groupby(["cohort", "patient", "record"]).size()
    coh, pt, rec = vc[vc >= 3].index[0]
    sub = man[(man["cohort"] == coh) & (man["patient"] == pt) & (man["record"] == rec)].sort_values("onset_sec").reset_index(drop=True)

    sub_mut = sub.copy()
    sub_mut.loc[2:, "terminated"] = ~sub_mut.loc[2:, "terminated"].astype(bool)
    sub_mut.loc[2:, "event_60m"] = ~sub_mut.loc[2:, "event_60m"].astype(bool)
    sub_mut.loc[2:, "offset_sec"] = sub_mut.loc[2:, "onset_sec"] + 50000.0
    sub_mut.loc[2:, "w6h_density"] = 0.12345
    sub_mut.loc[1, "terminated"] = not bool(sub_mut.loc[1, "terminated"])
    sub_mut.loc[1, "event_60m"] = not bool(sub_mut.loc[1, "event_60m"])
    sub_mut.loc[1, "offset_sec"] = sub_mut.loc[1, "onset_sec"] + 99999.0

    base_cols = [c for c in sub.columns if not c.startswith("f4_") and not c.startswith("f5_")]
    r_orig = m01.compute_chronological_f4_f5(sub[base_cols].copy())
    r_mut = m01.compute_chronological_f4_f5(sub_mut[base_cols].copy())
    f4_f5_cols = [c for c in r_orig.columns if c.startswith("f4_") or c.startswith("f5_")]
    pd.testing.assert_frame_equal(r_orig.loc[:1, f4_f5_cols], r_mut.loc[:1, f4_f5_cols])

    # Synthetic unresolved prior episodes at cur_tL = 1000 + 360 = 1360:
    # Ep 0: resolved termination at 500 <= 1360
    # Ep 1a (terminated after cur_tL): offset 2000 > 1360 -> MUST stay unresolved
    # Ep 1b (non-terminated, window extends past cur_tL): p_tL + 3600 = 4560 > 1360 -> MUST stay unresolved
    for ev60, off_s in [(True, 2000.0), (False, 5000.0)]:
        syn = pd.DataFrame([
            {"cohort": "SYN", "patient": "P1", "record": "R1", "onset_sec": 100.0, "offset_sec": 500.0, "terminated": True, "event_60m": True, "censored_before_60m": False, "w6h_density": 0.4},
            {"cohort": "SYN", "patient": "P1", "record": "R1", "onset_sec": 600.0, "offset_sec": off_s, "terminated": ev60, "event_60m": ev60, "censored_before_60m": False, "w6h_density": 0.6},
            {"cohort": "SYN", "patient": "P1", "record": "R1", "onset_sec": 1000.0, "offset_sec": 3000.0, "terminated": True, "event_60m": True, "censored_before_60m": False, "w6h_density": 0.8},
        ])
        res = m01.compute_chronological_f4_f5(syn).sort_values("onset_sec").reset_index(drop=True)
        row2 = res.iloc[2]
        assert row2["f4_n_prior_landmark_eps"] == 2
        assert row2["f4_n_prior_term_60m"] == 1
        assert row2["f4_n_prior_nonterm_60m"] == 0
        assert row2["f4_n_prior_unresolved_60m"] == 1


def test_censoring_unknown_and_transition_boundaries():
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    assert len(man) == 618
    assert man["patient"].nunique() == 201
    assert int(man["w6h_density"].notna().sum()) == 452
    assert int(man.loc[man["w6h_density"].notna(), "patient"].nunique()) == 106

    term_rows = man[man["terminated"].astype(bool)]
    assert set(term_rows["termination_type"].unique()).issubset({"AF_to_sinus", "AF_to_other_nonAF"})
    assert not (term_rows["next_rhythm_class"] == "BOUNDARY_END").any()

    bnd_rows = man[man["boundary_censored_end"].astype(bool) | (man["next_rhythm_class"] == "BOUNDARY_END")]
    assert (~bnd_rows["terminated"].astype(bool)).all()
    assert (bnd_rows["event_60m"].astype(int) == 0).all()

    cens_before = man[man["censored_before_60m"].astype(bool)]
    assert (cens_before["event_60m"].astype(int) == 0).all()

    assert (man["full_6h_preonset"].astype(bool)).all()
    assert np.allclose(man["w6h_unknown_sec"].values, 0.0, atol=1e-9)

    def_d = man[man["w6h_density"].notna()]
    assert ((def_d["w6h_burden"] > 0.0) & (def_d["w6h_burden"] < 1.0)).all()
    undef_d = man[man["w6h_density"].isna()]
    assert ((undef_d["w6h_burden"] <= 1e-12) | (undef_d["w6h_burden"] >= 1.0 - 1e-12)).all()

    # Check that no terminated episode transitions directly into an 'unknown' interval
    unk = ri[ri["rhythm"] == "unknown"][["cohort", "record", "start_sec"]]
    merged = term_rows.merge(unk, on=["cohort", "record"], how="inner")
    hits = merged[np.isclose(merged["offset_sec"], merged["start_sec"], atol=1e-4)]
    assert len(hits) == 0, f"Found {len(hits)} terminated episodes touching unknown rhythm"


def test_patient_and_record_separation_across_cohorts():
    m01 = _load_mod("m01", "scripts/01_build_manifest_and_features.py")
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    assert ri.groupby("patient")["cohort"].nunique().max() == 1
    assert man.groupby("patient")["cohort"].nunique().max() == 1

    # Synthetic record ID collision across two cohorts ("113") must not cross-contaminate F4/F5
    syn = pd.DataFrame([
        {"cohort": "COH_A", "patient": "PT_SHARED_TEST", "record": "113", "onset_sec": 100.0, "offset_sec": 500.0, "terminated": True, "event_60m": True, "censored_before_60m": False, "w6h_density": 0.4},
        {"cohort": "COH_B", "patient": "PT_SHARED_TEST", "record": "113", "onset_sec": 2000.0, "offset_sec": 3000.0, "terminated": True, "event_60m": True, "censored_before_60m": False, "w6h_density": 0.7},
    ])
    res = m01.compute_chronological_f4_f5(syn).sort_values("cohort").reset_index(drop=True)
    assert (res["f4_n_prior_landmark_eps"] == 0).all()
    assert (res["f5_n_prior_def_density"] == 0).all()


def test_calibration_and_bootstrap_artifacts_integrity():
    cal = pd.read_csv(BENCH / "results/calibration_results.csv")
    boot_ci = pd.read_csv(BENCH / "results/patient_bootstrap_confidence_intervals.csv")
    contrasts = pd.read_csv(BENCH / "results/paired_feature_arm_contrasts.csv")

    for col in ["cal_in_the_large_prob_diff", "cal_logit_intercept", "cal_slope"]:
        assert col in cal.columns
    for m in ["M17_LogisticHazard", "M23_SurvivalPFN"]:
        sub_cal = cal[(cal["validation"] == "LOCO") & (cal["model"] == m) & (cal["arm"] == "A5_ConvHistory_Pers")]
        assert len(sub_cal) == 1
        assert np.isfinite(sub_cal["cal_logit_intercept"].iloc[0])

    assert set(boot_ci.columns) != set(contrasts.columns)
    for m in ["M17_LogisticHazard", "M23_SurvivalPFN"]:
        for c_lbl in ["C_minus_A_Personalization_Beyond_ConvHistory", "B_minus_A_Density_Beyond_ConvHistory", "D_minus_C_Density_Beyond_Personalization"]:
            sub = contrasts[(contrasts["validation"] == "LOCO") & (contrasts["model"] == m) & (contrasts["contrast"] == c_lbl)]
            assert len(sub) == 1
            assert np.isfinite(sub["ci95_delta_macro_auroc_lo"].iloc[0])
            assert np.isfinite(sub["ci95_delta_macro_auroc_hi"].iloc[0])
