import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
BENCH = ROOT / "experiments/af_termination_survival_benchmark"


def _load_01():
    spec = importlib.util.spec_from_file_location("m01", str(BENCH / "scripts/01_build_manifest_and_features.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_lookahead_f4_f5_invariance():
    m01 = _load_01()
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    # Pick a patient with >= 3 episodes in the same record
    vc = man.groupby(["patient", "record"]).size()
    pt, rec = vc[vc >= 3].index[0]
    sub = man[(man["patient"] == pt) & (man["record"] == rec)].sort_values("onset_sec").reset_index(drop=True)

    # Corrupt all episodes AFTER index 1 (flip their termination, offset, density, censored status)
    sub_mut = sub.copy()
    sub_mut.loc[2:, "terminated"] = ~sub_mut.loc[2:, "terminated"].astype(bool)
    sub_mut.loc[2:, "event_60m"] = ~sub_mut.loc[2:, "event_60m"].astype(bool)
    sub_mut.loc[2:, "offset_sec"] = sub_mut.loc[2:, "onset_sec"] + 50000.0
    sub_mut.loc[2:, "w6h_density"] = 0.12345

    # Also perturb current episode (index 1) future outcome fields AFTER its landmark
    sub_mut.loc[1, "terminated"] = not bool(sub_mut.loc[1, "terminated"])
    sub_mut.loc[1, "event_60m"] = not bool(sub_mut.loc[1, "event_60m"])
    sub_mut.loc[1, "offset_sec"] = sub_mut.loc[1, "onset_sec"] + 99999.0

    # Recompute F4/F5 on both unmutated and mutated subset
    base_cols = [c for c in sub.columns if not c.startswith("f4_") and not c.startswith("f5_")]
    r_orig = m01.compute_chronological_f4_f5(sub[base_cols].copy())
    r_mut = m01.compute_chronological_f4_f5(sub_mut[base_cols].copy())

    f4_f5_cols = [c for c in r_orig.columns if c.startswith("f4_") or c.startswith("f5_")]
    pd.testing.assert_frame_equal(r_orig.loc[:1, f4_f5_cols], r_mut.loc[:1, f4_f5_cols])


def test_censoring_and_manifest_reconciliation():
    man = pd.read_parquet(BENCH / "results/canonical_episode_manifest.parquet")
    assert len(man) == 618
    assert man["patient"].nunique() == 201
    assert int(man["w6h_density"].notna().sum()) == 452
    assert int(man.loc[man["w6h_density"].notna(), "patient"].nunique()) == 106
    # Episodes censored before 60m must have event_60m == 0 (never falsely labeled terminated)
    cens_before = man[man["censored_before_60m"].astype(bool)]
    assert (cens_before["event_60m"].astype(int) == 0).all()
    # Undefined density iff w6h_burden is 0 or 1 or missing full 6h history
    def_d = man[man["w6h_density"].notna()]
    assert ((def_d["w6h_burden"] > 0.0) & (def_d["w6h_burden"] < 1.0)).all()
