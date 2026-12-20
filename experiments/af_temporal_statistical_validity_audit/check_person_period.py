"""Verify discrete-time interval conventions and summarize actual censoring."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("checked_survival", args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    times = np.array([1., 299., 300., 301., 600., 3600., 3601.])
    events = np.array([1, 0, 1, 0, 0, 1, 0])
    _, _, y, index = module.build_person_period(times, events, np.zeros((len(times), 1)))
    expected = [[1], [], [1], [0], [0, 0], [0] * 11 + [1], [0] * 12]
    for i, values in enumerate(expected):
        assert y[index == i].tolist() == values, f"case {i}: {y[index == i]}"
    data = pd.read_parquet(args.manifest)
    rows = []
    for cohort, group in data.groupby("cohort"):
        t = group.remaining_sec.to_numpy(float)
        e = group.terminated.to_numpy(int)
        censored = (e == 0) & (t < 3600)
        partial = censored & (np.abs(t / 300 - np.round(t / 300)) > 1e-9)
        rows.append({"cohort": cohort, "episodes": len(group), "patients": group.patient.nunique(),
                     "censored_before_1h": int(censored.sum()), "censored_inside_bin": int(partial.sum()),
                     "censored_in_first_bin": int((censored & (t < 300)).sum()),
                     "events_at_bin_boundary": int(((e == 1) & (t <= 3600) & (np.abs(t / 300 - np.round(t / 300)) <= 1e-9)).sum())})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Seven interval boundary checks passed.")


if __name__ == "__main__":
    main()
