"""Export frozen SurvivalPFN distributions for all matched feature ablations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_matched import HORIZONS, KEY, PRIOR, SPECS, SurvivalEstimator, prepare, splits

GRID = np.unique(np.r_[0, 5, 10, 15, 30, 45, np.arange(60, 7201, 60), HORIZONS]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    root = args.artifact
    data = prepare()
    stored = pd.read_parquet(root / "cpu_matched" / "held_out_predictions.parquet").query(
        "model == 'SurvivalPFN'"
    )
    estimator = SurvivalEstimator(device="cuda:0", model_path=str(root / "survivalpfn_v0.1.pt"),
                                  calibrate=False)
    out = root / "pfn_distributions"
    out.mkdir(exist_ok=True)
    grid = torch.as_tensor(GRID, device="cuda")
    pd.DataFrame({"seconds": GRID}).to_csv(out / "grid.csv", index=False)
    count = 0
    for protocol, split, mask in splits(data):
        result = []
        for population in ("all", "complete_previous"):
            frame = data if population == "all" else data[data.prior_available.eq(1)]
            train, test = frame[~mask.loc[frame.index]], frame[mask.loc[frame.index]]
            assert set(train.patient).isdisjoint(test.patient)
            for spec, columns in SPECS.items():
                if population == "all" and PRIOR in columns:
                    continue
                estimator.fit(X=train[columns].to_numpy(dtype=np.float32),
                              T=train.duration.to_numpy(dtype=np.float32),
                              delta=train.terminated.to_numpy(dtype=np.float32))
                dist = estimator.predict_event_distribution(test[columns].to_numpy(dtype=np.float32))
                values = dist.survival_function(grid).cpu().numpy()
                assert np.isfinite(values).all() and (np.diff(values, axis=1) <= 1e-6).all()
                medians = dist.median().cpu().numpy()
                assert np.isfinite(medians).all()
                expected = stored[(stored.protocol == protocol) & (stored.split.astype(str) == split)
                                  & (stored.population == population) & (stored.spec == spec)].set_index(KEY)
                aligned = expected.loc[pd.MultiIndex.from_frame(test[KEY])]
                np.testing.assert_allclose(1 - values[:, np.searchsorted(GRID, HORIZONS)],
                    aligned[[f"risk_{int(t)}" for t in HORIZONS]].to_numpy(), atol=3e-5, rtol=2e-5)
                result.append(test[KEY].assign(protocol=protocol, split=split, population=population,
                                               spec=spec, median_seconds=medians, survival=values.tolist()))
        output = pd.concat(result, ignore_index=True)
        output.to_parquet(out / f"{protocol}_{split}.parquet", index=False)
        count += len(output)
        print(protocol, split, len(output), flush=True)
    assert count == len(stored)
    print(f"Verified and exported {count:,} distributions.", flush=True)


if __name__ == "__main__":
    main()
