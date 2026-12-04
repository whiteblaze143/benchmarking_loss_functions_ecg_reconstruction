"""Test whether the timing and lengths of prior AF runs improve prognosis."""
import numpy as np
import pandas as pd

from ambulatory_history_ablation import KEY, compare, tables


def prepare():
    source = pd.read_parquet(tables / "onset.parquet").set_index(KEY + ["hours"], verify_integrity=True)
    history = source.xs(6, level="hours").query("status == 'defined'").copy()
    assert history.unknown_sec.eq(0).all()
    recent = source.xs(1, level="hours").loc[history.index]
    middle = source.xs(3, level="hours").loc[history.index]
    assert recent.unknown_sec.eq(0).all() and middle.unknown_sec.eq(0).all()
    assert np.allclose(recent.end, history.end) and np.allclose(middle.end, history.end)
    history["burden_0_to_1h"] = recent.af_sec / 3600
    history["burden_1_to_3h"] = (middle.af_sec - recent.af_sec) / 7200
    history["burden_3_to_6h"] = (history.af_sec - middle.af_sec) / 10800
    weighted = (history.burden_0_to_1h + 2 * history.burden_1_to_3h
                + 3 * history.burden_3_to_6h) / 6
    assert np.allclose(weighted, history.burden)
    assert history[["burden_0_to_1h", "burden_1_to_3h", "burden_3_to_6h"]].apply(
        lambda column: column.between(-1e-9, 1 + 1e-9)).all().all()
    history["log_runs"] = np.log1p(history.runs)
    history["log_recency"] = np.log1p(history.recency_sec)
    history["log_median_run"] = np.log1p(history.median_sec)
    return history.reset_index()


if __name__ == "__main__":
    base = ["burden", "log_runs", "log_recency"]
    # Three disjoint burden bands replace their weighted average.
    timing = ["burden_0_to_1h", "burden_1_to_3h", "burden_3_to_6h", "log_runs", "log_recency"]
    lengths = ["longest_share", "log_median_run"]
    specs = {
        "history": base,
        "history_density": base + ["density"],
        "timed_burden": timing,
        "run_lengths": base + lengths,
        "timing_and_lengths": timing + lengths,
        "timing_lengths_density": timing + lengths + ["density"],
    }
    contrasts = [
        ("history", "history_density"),
        ("history", "timed_burden"),
        ("history", "run_lengths"),
        ("history", "timing_and_lengths"),
        ("timed_burden", "timing_and_lengths"),
        ("run_lengths", "timing_and_lengths"),
        ("timing_and_lengths", "timing_lengths_density"),
    ]
    extended = []
    rows = compare(prepare(), "history_structure", specs, contrasts, extended_rows=extended)
    pd.DataFrame(rows).to_csv(tables / "ambulatory_history_structure_ablation.csv", index=False)

    pd.DataFrame(extended).to_csv(tables / "ambulatory_history_structure_extended_metrics.csv", index=False)
