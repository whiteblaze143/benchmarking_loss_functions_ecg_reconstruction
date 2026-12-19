# Observed AF and non-AF transitions

The audit reconstructs alternating observed rhythm intervals from the four cohort timelines. A transition is counted only when an AF interval and a non-AF interval touch at a known boundary. Recording edges, unknown rhythm and gaps censor the neighboring intervals. Non-AF includes the source's non-AF categories and is not necessarily sinus rhythm.

| Cohort | Observed AF hours | Confirmed AF-to-non-AF transitions | Per AF hour (95% patient-bootstrap interval) | Observed non-AF hours | Confirmed non-AF-to-AF transitions | Per non-AF hour (95% patient-bootstrap interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IRIDIA | 1,608.5 | 340 | 0.21 (0.16–0.27) | 5,078.6 | 364 | 0.072 (0.059–0.085) |
| LTAFDB | 1,033.0 | 3,243 | 3.14 (1.78–5.08) | 901.9 | 3,244 | 3.60 (2.10–5.73) |
| SHDB | 456.0 | 751 | 1.65 (0.97–2.61) | 1,874.5 | 729 | 0.39 (0.23–0.62) |
| Zenodo | 711.8 | 1,052 | 1.48 (0.50–3.35) | 5,571.9 | 1,055 | 0.19 (0.07–0.35) |

Rates divide confirmed transitions by observed time in the originating state. The 2,200 bootstrap draws resample complete patient clusters within each cohort. Observed time from intervals with unknown entry is included in the rate denominator. The separate Weibull estimates use intervals with witnessed entry and treat unknown exits as right-censored. They are exploratory episode-weighted fits without patient frailty.

The cohort rates reflect annotation conventions, episode fragmentation, selection and observation coverage as well as rhythm dynamics. The Zenodo 0/1 AF-label mapping is empirically confirmed. Comparing these rates with fixed-baseline density, modeling patient-level recurrence and termination jointly, and evaluating informative observation remain pending.
