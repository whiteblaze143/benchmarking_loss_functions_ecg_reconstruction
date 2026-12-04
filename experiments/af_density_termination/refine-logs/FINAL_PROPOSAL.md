# Can a patient's previous AF episodes predict persistence?

**Problem anchor.** Determine whether ambulatory rhythm history improves prediction of near-term AF persistence beyond burden, episode count, and recency. Evaluate on held-out cohorts using the same episodes and quantify uncertainty by patient.

## Proposed method

Use the previous fully observed episode in the same recording as a one-feature measure of persistence history. At the index onset, retrieve the most recent prior run whose onset and annotation-defined offset are both observed inside the preceding six hours. Add its log duration and an availability indicator to the existing logistic model. A prespecified second version replaces log duration with the fraction of completed prior runs that lasted more than one hour. Restrict this summary to completed runs for the pilot and report the resulting selection explicitly. The prior run's order and full boundaries distinguish these features from the longest or median length of clipped runs already tested.

The primary question is whether the most recent episode's duration improves the same one-hour endpoint tested in the abstract. The secondary question is whether density adds anything after this direct comparator. The 30-minute update would be a separate prediction question for episodes still ongoing, undertaken only if the onset-stage evidence justifies it. The endpoint is annotation-defined offset, and this work evaluates prognosis under observed care.

## Prior evidence and scope

The model-form, lookback, expanded-coverage, and history-structure ablations repeatedly found no clear gain from adding density. That evidence is specific to density and the tested representations. It leaves open whether the previous fully observed episode is a better predictor than the geometry of the history window. [Most recent ablation](../reports/AMBULATORY_HISTORY_STRUCTURE_ABLATION.md)

Previous work has modeled AF episode patterns as history dependent. Device studies have examined how the chance of an ongoing episode ending changes with elapsed time. This proposal tests a narrower question on rhythm-annotated ambulatory ECG and makes no priority or treatment claim. [Henriksson et al.](https://lup.lub.lu.se/search/publication/9f8dc117-df16-491a-945e-657f3f364024) · [Spitaler et al.](https://pubmed.ncbi.nlm.nih.gov/43020134/)

## Planning gate

The dominant contribution would be a matched test of whether a patient's prior completed AF episode improves short-term prediction in a different cohort. A small logistic model is adequate for that question. The chief risks are recording-length selection, outcome imbalance, weak external support, and retrospective feature availability. Open model searches, ECG encoders, and learned sequence models would make attribution harder at the current sample size.
