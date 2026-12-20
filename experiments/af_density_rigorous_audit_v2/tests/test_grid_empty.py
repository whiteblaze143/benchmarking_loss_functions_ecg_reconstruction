import pandas as pd

import run_real_data_audit as runner


def test_sensitivity_grid_records_empty_population_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_episode_table", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "load_all_three_cohorts", lambda *args, **kwargs: [])
    first = runner.run_exp3_sensitivity_grid(tmp_path, tmp_path, tmp_path, tmp_path, initial_records=[])
    assert len(first) == 16
    assert (first.n_elig == 0).all()
    assert (first.status == "no eligible episodes").all()
    monkeypatch.setattr(runner, "build_episode_table", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("recomputed")))
    resumed = runner.run_exp3_sensitivity_grid(tmp_path, tmp_path, tmp_path, tmp_path, initial_records=[])
    assert len(resumed) == 16


def test_cox_training_fold_excludes_constant_predictors():
    train = pd.DataFrame({"present": [1, 1, 1], "density": [0.1, 0.3, 0.2]})
    assert runner._varying_training_features(train, ["present", "density"]) == ["density"]
