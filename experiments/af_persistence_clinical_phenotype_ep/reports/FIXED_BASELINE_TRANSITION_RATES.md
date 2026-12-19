# Fixed-baseline density and later rhythm transitions

The analysis calculates burden and density during the first 24, 48, or 72 hours of a recording, requiring at least 95% known rhythm coverage. It then counts observed AF-to-non-AF and non-AF-to-AF transitions after the cutoff. The rate denominator is subsequent observed time in the originating state. A state already present at the cutoff contributes its observed post-cutoff time. Unknown rhythm and recording gaps contribute no state time or transition.

Each cohort and transition direction uses a Poisson rate model with an exposure offset, baseline density and baseline burden. Standard errors are clustered by patient. The density coefficient is a rate ratio for a 0.1 increase in density at fixed burden. The models summarize repeated transitions over the observed follow-up and assume a constant rate conditional on the covariates.

| Cohort | Baseline | Subsequent transition | Patients | Events | Density rate ratio (clustered 95% interval) |
| --- | ---: | --- | ---: | ---: | --- |
| IRIDIA | 24 h | AF to non-AF | 27 | 59 | 0.98 (0.82–1.17) |
| IRIDIA | 24 h | non-AF to AF | 34 | 58 | 0.80 (0.67–0.95) |
| Zenodo | 48 h | AF to non-AF | 17 | 488 | 0.90 (0.70–1.16) |
| Zenodo | 48 h | non-AF to AF | 22 | 487 | 0.71 (0.59–0.84) |

At 48 hours, the Zenodo entry-rate analysis used 22 patients and the termination-rate analysis used 17. Patients with no observed follow-up in a state cannot contribute exposure to that state's model. These denominators differ from the fixed-baseline prediction study, which additionally requires a subsequent known-onset AF episode lasting beyond the six-minute landmark.

The estimates are exploratory, with few independent patients and potentially highly unequal episode counts. The intervals do not account for uncertainty in the baseline density measurement. Non-AF includes the source's non-AF categories, and Zenodo AF_annotation polarity is empirically confirmed. Models of elapsed-state duration, patient frailty, observation processes and treatment remain to be investigated.

## Patient influence and refitting uncertainty

Patient-cluster bootstrap intervals refit the full rate model in each draw. For Zenodo at 48 hours, the termination rate ratio was 0.90 with a bootstrap interval of 0.34–1.34. The entry rate ratio was 0.71 with an interval of 0.44–0.82. The IRIDIA 24-hour intervals were 0.41–1.32 for termination and 0.51–1.09 for entry. These replace the normal intervals as the preferred description of uncertainty for these four sparse comparisons.

The most prolific Zenodo patient accounted for 38% of observed transitions in each direction. Omitting one patient at a time moved the Zenodo termination estimate from 0.69 to 0.98 and the entry estimate from 0.62 to 0.74. The bootstrap had 2,166 valid termination draws and 2,200 valid entry draws out of 2,200. All leave-one-patient-out fits were estimable. Bootstrap uncertainty remains conditional on the reconstructed baseline density and observed follow-up.
