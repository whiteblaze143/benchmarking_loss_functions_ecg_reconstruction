"""Replay locked prior outcome availability and compare frozen expanded counts."""
import argparse

import numpy as np
import pandas as pd

from audit_strict_parity import KEY

COUNTS = ["f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "f4_n_prior_resolved_60m"]


def replay_locked(frame):
    """Return counts at each episode's six-minute landmark, by recording."""
    result = np.zeros((len(frame), 3), dtype=int)
    for indices in frame.groupby(KEY[:3]).indices.values():
        block = frame.iloc[indices]
        onset = block.onset_sec.to_numpy()
        event = block.event_60m.to_numpy(dtype=bool)
        censored = block.censored_before_60m.to_numpy(dtype=bool)
        resolution = np.where(event, block.offset_sec, onset + 3960)
        available = (onset[None, :] < onset[:, None]) & (
            resolution[None, :] <= onset[:, None] + 360
        )
        positive = (available & event[None, :]).sum(axis=1)
        negative = (available & (~event & ~censored)[None, :]).sum(axis=1)
        result[indices] = np.column_stack([positive, negative, positive + negative])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "locked", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    locked = pd.read_parquet(args.locked, columns=KEY + COUNTS + [
        "offset_sec", "event_60m", "censored_before_60m",
    ])
    if not np.array_equal(replay_locked(locked), locked[COUNTS].to_numpy()):
        raise SystemExit("Independent locked replay disagrees with frozen counts")
    current = pd.read_parquet(args.current, columns=KEY + COUNTS + ["is_strict_6h_manifest"])
    paired = locked.merge(current[current.is_strict_6h_manifest], on=KEY,
                          validate="one_to_one", how="outer", indicator=True,
                          suffixes=("_locked", "_expanded"))
    if not paired["_merge"].eq("both").all():
        raise SystemExit("Episode populations differ")
    rows = []
    for cohort, frame in [("Pooled", paired), *paired.groupby("cohort")]:
        for field in COUNTS:
            a, b = frame[field + "_locked"], frame[field + "_expanded"]
            rows.append(dict(cohort=cohort, field=field, episodes=len(frame),
                             locked_zero=int(a.eq(0).sum()), expanded_zero=int(b.eq(0).sum()),
                             increased=int(b.gt(a).sum()), decreased=int(b.lt(a).sum()),
                             total_change=int((b-a).sum())))
    pd.DataFrame(rows).to_csv(args.output, index=False)
