# Zero burden and selection

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

The full population and density-defined sample represent different episode distributions. Zero preceding burden is strongly associated with first eligible episodes (82.5% versus 17.5% for defined density), longer observed remaining duration and fewer later eligible episodes. Later episodes are used only as descriptive evidence of recording opportunity. Differences may reflect cohort mix, patient selection and the structure of the monitoring period. No causal phenotype is identified.

| population | episodes | patients | km_60 | remaining_sec_median | first_eligible_fraction | first_annotated_fraction | time_monitored_hours_median | record_length_hours_median | prior_history_fraction | future_eligible_episodes_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_eligible | 618 | 201 | 0.5664 | 2016 | 0.3495 | 0.178 | 16.09 | 24 | 0.6505 | 2 |
| zero_burden | 166 | 128 | 0.2008 | 9844 | 0.8253 | 0.6627 | 19.17 | 24 | 0.1747 | 0 |
| density_defined | 452 | 106 | 0.7014 | 931.4 | 0.1748 | 0 | 15.26 | 24 | 0.8252 | 3 |

Zero burden is explicitly encoded in the two-part model. Positive burden is centered around its positive-sample mean; defined density is centered at its observed mean and multiplied by availability. Centered zero contributions for undefined histories correspond to the separate presence indicator. The presence effect is evaluated at the positive-sample centers. Z4 adds conventional history and prior-run availability; Z5 adds earlier resolved termination history.

| model | feature | hr | lo | hi | episodes | patients |
| --- | --- | --- | --- | --- | --- | --- |
| Z1 | preceding_af | 2.246 | 1.733 | 2.911 | 618 | 201 |
| Z2 | preceding_af | 2.256 | 1.728 | 2.945 | 618 | 201 |
| Z2 | conditional_burden | 1.002 | 0.9674 | 1.038 | 618 | 201 |
| Z3 | preceding_af | 2.404 | 1.851 | 3.123 | 618 | 201 |
| Z3 | conditional_burden | 0.9861 | 0.9475 | 1.026 | 618 | 201 |
| Z3 | conditional_density | 0.9472 | 0.9004 | 0.9965 | 618 | 201 |
| Z4 | preceding_af | 1.428 | 0.5606 | 3.636 | 618 | 201 |
| Z4 | conditional_burden | 1.008 | 0.9655 | 1.052 | 618 | 201 |
| Z4 | conditional_density | 1.037 | 0.9646 | 1.116 | 618 | 201 |
| Z5 | preceding_af | 1.274 | 0.5263 | 3.084 | 618 | 201 |
| Z5 | conditional_burden | 0.9794 | 0.9367 | 1.024 | 618 | 201 |
| Z5 | conditional_density | 1.056 | 0.9837 | 1.133 | 618 | 201 |

In the presence-only model, the termination HR for preceding AF versus no preceding AF is 2.246 (1.733–2.911). With all conventional history and individual termination outcomes this estimate becomes 1.274 (0.526–3.084), underscoring overlap and selection. The full [two-part model table](../results/zero_burden_models.csv) includes individual cohorts and patients contributing both history statuses. [Selection table](../results/density_population_selection.csv) includes corresponding subgroup composition and available-observation summaries.
