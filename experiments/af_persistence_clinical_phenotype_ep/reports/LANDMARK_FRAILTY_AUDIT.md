# Duration dependence with landmark-selected recurrent episodes

For patient i, let Z be gamma frailty with mean 1 and variance θ. Given Z, episode survival to t is exp(−Z H(t)), where H is the baseline cumulative hazard. For a specified set of nominated episodes that all survive their entry times L, the cluster likelihood is

```text
(product of baseline hazards at the observed failures)
× E[Z^d exp(−Z sum H(exit))] / E[exp(−Z sum H(entry))]
```

The denominator conditions on joint entry before integrating. Equivalently, conditional on entry the frailty remains gamma with the same shape and an increased rate of 1/θ + sum H(L). The earlier calculation used the pre-entry frailty distribution on post-entry hazard increments. The replay keeps patient-specific risk at frailty 1, single-episode marginal risk, cluster-entry marginal risk, and patient-balanced cluster-entry risk as distinct outputs.

The conditional model assumes a specified nominated set. For actual recurrent monitoring, the number of observable episodes may depend on frailty. The separate simulation generates a Poisson number of episode opportunities with rate proportional to frailty and estimates the joint count and duration likelihood, including patients with zero episodes. That likelihood requires the full opportunity counts and untruncated durations. The clinical replay uses the selected-entry model as a sensitivity because the manifest contains landmark-selected episodes.

An independent quadrature test reproduced the closed-form likelihood on a multiepisode example. Across 16 simulations per condition, the selected-entry model recovered median shapes of 0.724, 1.011, and 1.402 for true shapes of 0.7, 1.0, and 1.4 with frailty variance 0.6. When opportunity count depended on frailty, the joint model recovered median shape 1.004 and frailty variance 0.631. Ignoring the count process in the landmark-selected subset yielded 1.098 and 0.184.

## Four-cohort six-minute landmark

The sample included 734 episodes from 217 patients. The observed Kaplan–Meier probability of termination within the next hour was 59.4%. The shared frailty fit reached the zero-variance boundary, yielding the same 62.7% fitted probability as the independent Weibull. The independent exponential, lognormal, log-logistic and piecewise exponential fits estimated 31.9%, 63.3%, 64.0%, and 61.2%, respectively. These are descriptive in-sample probabilities. The shape estimate of 0.200 summarizes the selected episode sample under the fitted Weibull assumptions.

The comparison does not identify a biological mechanism or rule out patient heterogeneity. The fitted survival models and nominal AIC values are reported across landmarks and cohorts. Patient-clustered parameter uncertainty, a flexible spline comparator, external calibration, and a clinical fit that models the observation and episode-count processes jointly remain pending.

## Observed landmark uncertainty

The observed Kaplan–Meier termination estimates were independently reproduced and patient-cluster bootstrap intervals were calculated using 2,200 draws per landmark. The aggregate estimates and intervals are in `results/landmark_km_patient_bootstrap.csv`. These intervals apply to observed estimates, not the fitted frailty model; landmark populations differ.
