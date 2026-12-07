"""Restore recording and episode keys to the frozen source-annotation feature table."""
import pandas as pd

from run_all import FROZEN, HOUR


def source_episodes(tables):
    rhythms = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    keys = []
    for (cohort, record), group in rhythms.groupby(["cohort", "record"]):
        annotation = list(group.sort_values("start_sec").itertuples())
        first = 0
        while first < len(annotation):
            if annotation[first].rhythm != "AF":
                first += 1
                continue
            last = first
            while last + 1 < len(annotation) and annotation[last + 1].rhythm == "AF":
                last += 1
            onset, offset = annotation[first].start_sec, annotation[last].end_sec
            if onset >= 6 * HOUR and first and annotation[first - 1].rhythm != "unknown":
                keys.append(dict(cohort=cohort, record=record, run=first,
                                 patient=f"{cohort}:{annotation[first].patient}",
                                 end=onset, duration=offset - onset,
                                 terminated=last + 1 < len(annotation)
                                 and annotation[last + 1].rhythm != "unknown"))
            first = last + 1
    indexed = pd.DataFrame(keys)
    frozen = pd.read_parquet(tables / "onset_source_features.parquet")
    shared = ["cohort", "patient", "end", "duration", "terminated"]
    pd.testing.assert_frame_equal(indexed[shared], frozen[shared], check_dtype=False)
    return frozen.assign(record=indexed.record, run=indexed.run)
