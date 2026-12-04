# What AF density tells us about Holter recordings

## Page 1 · Start with two rhythm histories

> Chris, we compared two six-hour windows with almost the same amount of AF. In one, about 11 minutes of AF were spread across ten runs and density was 0.711. In the other, about 11 minutes occurred in one uninterrupted run and density was 1.000. The number tells us how concentrated AF was in time. A short single run can score one, and several tightly spaced runs can also score close to one.

[Worked examples](../figures/understanding_af_density.pdf) · [12-case rhythm atlas](../figures/six_hour_rhythm_atlas.pdf)

**How often does it reach the ceiling?** Of 1,641 complete six-hour windows, 448 had defined density under the fully known-rhythm rule. Of those, 306 (68.3%) scored at least 0.99, including 46 with multiple runs. The other windows had no AF (638), continuous AF (206), or unknown rhythm (349). The 68.3% applies to windows where density could be calculated. [Density distributions](E01_density_characterization.md)

**Does high density mean longer episodes or fewer offsets?** Among windows with defined density, median longest-run duration was 97 minutes at density ≥0.99 and 55 minutes below 0.99. The crude rates were 0.54 and 7.48 observed offsets per AF hour, respectively. Higher density also went with fewer offsets after accounting for burden and cohort. This describes the same rhythm timeline used to calculate density, and the offset can lead to a rhythm other than sinus. [Same-window results](E02_density_and_termination_characterization.md)

**How sensitive is the measurement?** Changing the observation window or rhythm definition can change the estimate. For example, LTAFDB windows with defined density at both durations had a median absolute change of 0.053 when comparing three and six hours. In 25 six-hour windows with unknown rhythm, the range across tested whole-interval assignments was at least 0.10. Repeat recordings provided too few patients with two defined values to estimate longitudinal reliability. [Reliability checks](E06_density_reliability.md)

## Page 2 · Does density tell us what happens next?

**Before onset.** We calculated density from the six hours ending just before onset for 3,055 eligible episodes in 134 patients. The adjusted termination hazard ratio was 1.07 per 0.10 higher density after accounting for burden, run count and time since prior AF. Including the longest-run share reduced it to 1.05. Excluding nine high-contributing patients removed 38% of episodes and reduced the estimate to 1.03 (95% CI 0.98–1.08). The clearest association was within the first six minutes. The estimate among episodes that persisted to six minutes was close to one. [Analysis and sensitivity checks](E03_preceding_density_and_termination.md)

**While AF is ongoing.** At 30 minutes, recent density includes the first 30 minutes of the ongoing episode. Its adjusted association with termination in the next hour was uncertain. Density measured exclusively before onset gave an estimate close to null. The within-burden analysis supported just one 30-minute comparison for recent density, so we have limited evidence about whether the result generalizes across cohorts. [Landmark analysis](E04_density_and_conditional_termination.md)

**Does density improve prediction beyond burden and episode history?** Adding it to burden, count and recency increased patient-held-out one-hour AUC by 0.008 (95% paired interval −0.004 to 0.021). When we held out whole cohorts and repeated training and censoring estimation in each bootstrap draw, every cohort's interval included zero. With longest-run share already included, the one-hour AUC change ranged from −0.051 to +0.004 across cohorts. All refit intervals still included zero. Calibration differed across cohorts. At six hours, each cohort had fewer than ten observed episodes still in AF. [Held-out analysis](../tables/external_refit_bootstrap_one_hour.csv)

**What about recurrence?** Six-minute recurrence after an observed offset showed a positive adjusted association with recent density, but the simpler association pointed in the opposite direction. The adjusted result was similar across rhythm definitions. It is a separate outcome and remains exploratory. [Recurrence results](E05_density_and_reinitiation.md)

> My takeaway is that density adds context about the timing of AF. For an individual Holter, I’d read it alongside total burden, longest episode and episode count. The available data provide little evidence that density reliably improves prediction of the next termination. I’d like to review a few ECGs with you to check what the annotation-defined offsets represent.

[Blinded ECG review](../clinical_review/blinded_transition_strips.pdf) · [Technical report](FINAL_TECHNICAL_REPORT.md)
