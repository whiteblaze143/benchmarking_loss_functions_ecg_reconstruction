# Conditional temporal specificity of AF density

**Status: proposed analysis; the exact constrained-surrogate experiment has not been run.**

## Question

Does the observed arrangement of AF intervals carry information beyond total AF burden and the count and duration distribution of episodes, and is any residual score associated with a later persistence outcome?

Earlier analyses examine temporal neighborhoods, density strata, burden-adjusted clinical associations, and episode dynamics. They do not implement the same within-window null that holds burden, episode count, and the episode-duration multiset fixed while changing placement/order. Those prior results do not answer this question.

## Frozen comparison

For each eligible window, generate constrained surrogate interval arrangements preserving (1) total AF seconds, (2) episode count, and (3) the multiset of episode durations. Freeze boundary, minimum-gap, and placement rules and the random seed before testing outcomes. Compare observed density with the surrogate distribution. Mark a zero-variance null as non-estimable. Report infeasible windows rather than relaxing the constraints after seeing results.

If a later persistence association is evaluated, model it separately and account for burden, episode count/duration composition, landmark rhythm, and elapsed current-state duration. Use patient-level validation and present cohort-specific estimates. Because outcomes in the original cohorts have already been examined, this work is retrospective and exploratory. Zenodo outcomes remain gated.

Do not interpret a residual association as a mechanism, causal effect, or established independent biomarker.
