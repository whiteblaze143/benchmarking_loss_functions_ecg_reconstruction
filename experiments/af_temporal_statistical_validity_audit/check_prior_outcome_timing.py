"""Recompute stored prior one-hour outcome counts from earlier manifest rows."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.manifest)
    checks = []
    for (cohort, patient, record), group in data.groupby(["cohort", "patient", "record"], sort=False):
        group = group.sort_values("onset_sec")
        prior = []
        for current in group.itertuples(index=False):
            landmark = current.onset_sec + 360
            terms = sum(bool(p.terminated) and p.offset_sec <= p.onset_sec + 3960 and p.offset_sec <= landmark for p in prior)
            nonterms = sum(p.offset_sec >= p.onset_sec + 3960 and p.onset_sec + 3960 <= landmark for p in prior)
            checks.append({"cohort": cohort, "term_match": terms == current.f4_n_prior_term_60m,
                           "nonterm_match": nonterms == current.f4_n_prior_nonterm_60m,
                           "resolved_match": terms + nonterms == current.f4_n_prior_resolved_60m,
                           "prior_candidates": len(prior), "terms": terms, "nonterms": nonterms})
            prior.append(current)
    checks = pd.DataFrame(checks)
    rows = []
    for cohort, group in checks.groupby("cohort"):
        row = {"cohort": cohort, "episodes": len(group), "prior_candidates": int(group.prior_candidates.sum()),
               "prior_terminations": int(group.terms.sum()), "prior_nonterminations": int(group.nonterms.sum())}
        for column in ["term_match", "nonterm_match", "resolved_match"]:
            row[column + "_mismatches"] = int((~group[column]).sum())
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    if any(result[c].sum() for c in result if c.endswith("_mismatches")):
        raise ValueError("Prior-history counts disagree; inspect cohort aggregates")


if __name__ == "__main__":
    main()
