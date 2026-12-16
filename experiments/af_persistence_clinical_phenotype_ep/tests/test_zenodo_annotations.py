import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_zenodo_annotations import candidate_centers, source_inventory


def test_source_codes_and_missing_values_are_counted_separately(tmp_path):
    path = tmp_path / "synthetic.mat"
    with h5py.File(path, "w") as record:
        annotation = record.create_dataset("AF_annotation", data=[0, 1, np.nan, 2])
        annotation.attrs["MATLAB_class"] = "double"
        record["rr"] = [1, 1, 1, 1]
        record["QRSindex"] = [1, 2, 3, 4, 5]
    counts = source_inventory([path])
    assert [counts[name] for name in ("code0", "code1", "nan", "other")] == [1, 1, 1, 1]
    assert counts["rr_annotation_length_match"] == counts["qrs_one_longer"] == 1


def test_sampling_separates_short_nonaf_and_unknown_gaps():
    intervals = pd.DataFrame(dict(patient="synthetic", start_sec=[0, 60, 70, 130, 140],
                                  end_sec=[60, 70, 130, 140, 200],
                                  rhythm=["AF", "nonAF", "AF", "unknown", "AF"]))
    candidates = {(stratum, center) for _, stratum, center in candidate_centers(intervals)}
    assert ("nonaf_interruption_le_15s", 65) in candidates
    assert ("unknown_adjacent_to_af", 135) in candidates
    assert ("nonaf_interruption_le_15s", 135) not in candidates
