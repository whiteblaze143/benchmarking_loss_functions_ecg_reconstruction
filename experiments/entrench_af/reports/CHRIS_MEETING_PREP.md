# Meeting with Chris · Heart Rhythm abstract

## How I’d open

> Chris, the question is what we lose when we turn a daily AF total into an episode duration. Prior work used daily device burden to reconstruct episodes and study whether AF becomes less likely to terminate as it continues. We can test the reconstruction step because our Holters have rhythm annotations. We ran the comparison within the same recordings.
>
> The figure is the easiest way into it. Of 142 windows with at least six hours of total AF, 25 had no single annotated episode that long. The reconstruction also changed the estimated relationship between elapsed AF time and termination, although that difference got smaller when we applied the same six-minute minimum to both methods. I’d like your take on how to frame the clinical implication and how much of the termination analysis belongs in the abstract.

## If he asks what’s new

> We can observe both measurements on the same recordings. We know the total time spent in AF and where the annotated episodes start and stop. That lets us measure two consequences of using daily totals: how often they cross a duration threshold that no episode reached and how much they shift the estimated termination curve.

Spitaler and colleagues used pacemaker daily burden and continuity rules to reconstruct episodes for an analysis of early AF entrenchment. Our contribution is a within-recording check of the measurement approach in ambulatory Holters. The pacemaker population and much longer monitoring horizon are important when comparing the studies. [Spitaler et al., Heart Rhythm](https://pubmed.ncbi.nlm.nih.gov/43020134/)

## “Who was in the study?”

> We used three ambulatory Holter cohorts with rhythm annotations. They give us different recording lengths and AF populations. I’d name them here in the meeting and say “three ambulatory Holter cohorts” in the abstract.

| Cohort | What to say | Known-onset AF runs / patients | Matched native runs / reconstructions / patients |
|---|---|---:|---:|
| IRIDIA-AF | Belgian cohort enriched for paroxysmal AF. The source reports 19–95 hours of monitoring. Longer recordings let us check calendar-day bridging in a subset. | 364 / 143 | 265 / 136 / 101 |
| SHDB-AF | Japanese 24-hour Holters with clinical metadata, including AF subtype. | 729 / 65 | 549 / 46 / 44 |
| LTAFDB | Approximately 24-hour recordings from people with paroxysmal or sustained AF. This cohort contributed the most annotated runs. | 3,244 / 60 | 1,381 / 28 / 28 |
| Pooled | Counts depend on the analysis and its eligibility rules. | 4,337 / 268 | 2,195 / 210 / 173 |

[Cohort sources: IRIDIA-AF](https://www.nature.com/articles/s41597-023-02621-1) · [SHDB-AF](https://pmc.ncbi.nlm.nih.gov/articles/PMC11923129/) · [LTAFDB](https://physionet.org/content/ltafdb/1.0.0/) · [Frozen known-onset audit](../results/run_20261128T042010Z_cc84d8b0/aim1/onset_censoring_audit.csv) · [Matched comparison](../results/run_20261128T042010Z_cc84d8b0/aim2/matched_support_hazard_comparison.csv)

The numbers I’d keep beside me:

- **4,337 known-onset runs in 268 patients** for the broader episode analysis. Of those runs, 71 were right-censored at recording end.
- **2,195 completed annotated runs and 210 reconstructed durations in 173 patients** for the matched termination comparison. Both methods used the same observation support. The matched sample used 214 recording windows.
- **383 recording windows in 267 patients** for the separate threshold analysis. Of those windows, 142 accumulated at least six hours of AF and appear in Figure 1. The percentage is calculated per window.

## How to walk through Figure 1

> Each dot is one Holter window. The x-axis is all the AF time in that window. The y-axis is the longest uninterrupted annotated episode observed within it. The diagonal is where one episode accounts for all the recorded AF time. The orange diamonds fall below the six-hour episode line even though their daily totals reached six hours.

- **25/142 windows (17.6%, 95% CI 11.1%–24.5%)** met the total-time threshold without a single annotated episode of that length. The other 117 met both thresholds.
- The result was **18.0%** when restricted to windows with at least 99% known rhythm, and **13.2%** when the continuity definition bridged non-sinus gaps.
- Six hours is an illustrative threshold for comparing duration measures. If Chris asks for the clinical takeaway, say: “When the duration of a single episode matters, show the longest annotated episode alongside the total time in AF.” The study measured rhythm and timing, with no treatment or outcome comparison.

[Figure 1 for author review](publication_figures/hrs/HRS_2027_Six_Hour_Windows_Review.pdf) · [Frozen threshold results](../results/run_20261128T042010Z_cc84d8b0/aim2/threshold_disagreement.csv)

## “What happened to termination?”

> We kept the Holter observation support matched and changed how duration was measured. In one analysis we used completed annotated episodes. In the other we summed AF in recording-aligned 24-hour blocks with at least six minutes of AF. Adjacent qualifying blocks were joined if either contained at least 1,400 minutes of AF. We fit Weibull models with a shared patient frailty term to account for repeated episodes and used paired patient-level bootstrap intervals.

- **Primary result.** The Weibull shape moved from **0.604** for annotated episodes to **1.027** for daily-burden reconstructions. The paired difference was **+0.423** (95% CI 0.283–0.614). In this model, a shape below 1 means the estimated termination rate falls as an episode continues. A value near 1 indicates a nearly constant fitted rate.
- **The six-minute sensitivity is the one to volunteer.** With a common six-minute minimum and delayed entry, the difference fell to **+0.162** (95% CI −0.016 to 0.393). Short episodes and eligibility explain part of the primary contrast. The adjusted comparison is less precise and its interval includes zero.
- **Other checks.** The change remained positive without frailty (**+0.582**), with at least 99% known rhythm (**+0.431**), under non-sinus gap continuity (**+0.415**) and in the single-cohort calendar-day analysis (**+0.606**). The calendar-day analysis included 68 reconstructed durations and only three midnight bridges.
- **An intuitive comparison if asked.** Among completed durations exceeding six minutes, **53.8%** of annotated runs and **20.0%** of reconstructed durations fell within the next hour. For daily totals, this is a comparison of reconstructed lengths. The annotated runs are the measure with observed rhythm endpoints.

[Frozen paired bootstrap](../results/run_20261128T042010Z_cc84d8b0/aim2/paired_aggregation_bootstrap.csv) · [Coverage checks](../results/run_20261128T042010Z_cc84d8b0/aim2/coverage_sensitivity_aggregation.csv) · [Landmark estimates](publication_figures/source_data/HRS_Principal_PanelB_conditional_1h.csv)

## Questions Chris may push on

**“Could missing rhythm break one long episode into shorter runs?”**

> Yes. The result is about annotated continuity. Only five of the 25 discordant windows were entirely free of unknown rhythm. The result was similar under the 99% known-rhythm restriction, although even short unknown gaps can obscure continuity.

**“Does this contradict the pacemaker study or prove entrenchment?”**

> The result tells us how estimated duration dependence changes when we aggregate these Holters. Pacemakers observe a different population over a longer period. The study doesn’t establish how much of the duration dependence comes from a biological process. The matched comparison also selects completed durations, and short Holters offer limited information about very long episodes.

**“How much weight should we put on frailty?”**

> It’s a way to account for patient-level differences in the model. Many patients contribute only one reconstructed duration, so some cohort-specific frailty estimates are weakly identified. That’s why I’d discuss the simpler model alongside the shared-frailty model and show the common-minimum analysis.

**“Is the pooled finding driven by one cohort?”**

> LTAFDB supplies most of the matched annotated runs, so I’d be careful about presenting the pooled effect as typical of each cohort. The cohort-specific point estimates for the Weibull shape change are all positive, about +0.36, +0.33 and +0.60 in the order shown above. Some intervals are wide.

## What I’d ask Chris to decide

1. “Would you lead with the one-in-six finding and use termination as the second result, or is the stronger Heart Rhythm opening the direct test of episode reconstruction?”
2. “Does the six-hour example read clearly as an illustration? Would you change how we explain annotated continuity and unknown rhythm?”
3. “Is our comparison with the pacemaker study fair? Where would you draw the line between what the Holter data show and the biological interpretation?”
4. “Is the paired scatter the figure you’d want reviewers to see first? Does the common six-minute sensitivity get enough weight in the abstract?”

[Current abstract](HRS_2027_Abstract.md) · [Technical review brief](CHRISTOPHER_REVIEW_BRIEF.md)
