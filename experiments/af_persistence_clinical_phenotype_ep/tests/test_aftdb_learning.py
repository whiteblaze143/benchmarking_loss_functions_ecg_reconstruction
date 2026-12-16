import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_aftdb_learning import verify_files


def test_downloads_match_publisher_checksums():
    assert verify_files() == 90


def test_overlap_and_method_counts_cover_all_learning_records():
    directory = Path(__file__).resolve().parents[1] / "results"
    overlap = pd.read_csv(directory / "aftdb_learning_overlap.csv")
    support = pd.read_csv(directory / "aftdb_learning_method_support.csv")
    assert overlap.records.sum() == 30
    assert (overlap.unique_waveform_match + overlap.multiple_waveform_matches + overlap.unmatched
            == overlap.records).all()
    assert support.groupby("group").records.sum().to_dict() == {"N": 10, "S": 10, "T": 10}
