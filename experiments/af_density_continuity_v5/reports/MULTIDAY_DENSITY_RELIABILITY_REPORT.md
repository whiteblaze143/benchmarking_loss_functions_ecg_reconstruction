# Multiday AF-density reliability

**Status: not estimated from qualified data.**

## What prior results show

An older independent-window analysis reports density ICCs of 0.000 at 6 h (60 patients, 186 windows) and 0.049 at 12 h (37 patients, 105 windows), with wide 95% intervals that include zero. A separate cross-horizon analysis reports density ICC 0.530 and rank correlation 0.723, versus burden ICC 0.905 and rank correlation 0.947. These are materially different estimands and have not been reconciled. Neither supports a single combined reliability estimate.

Existing multiday summaries report that strict 100% known-time coverage leaves 29 episodes/19 patients at 48 h and no feasible 72 h set in one analysis; a separate >=95% coverage analysis increases counts but is dominated by provisional Zenodo data. These counts describe feasibility under specific historical pipelines, not validated reliability.

## What remains unanswered

There is no qualified 24, 48, or 72 h independent-window estimate with patient-clustered uncertainty, within-patient SD, between-patient variance, Spearman correlation, and Bland–Altman limits. No result should yet be stated as “density is reliable/unreliable over multiple days.”

## Analysis required

After source verification, form adjacent non-overlapping windows of equal duration per patient. Estimate absolute-agreement ICC and variance components, within-patient SD, Spearman correlation, Bland–Altman mean difference and limits, and matched burden measures. Bootstrap patients, not windows. Report undefined-density and density-equals-one frequencies at each duration. Present the 6–72 h results by source cohort and do not pool across cohorts unless the measurement definition and sampling frame are compatible.

See the frozen design and gates in `docs/science-superpowers/plans/2026-12-17-af-density-longitudinal-phenotype-plan.md` and the overlap audit in `PRIOR_EXPERIMENT_OVERLAP.md`.
