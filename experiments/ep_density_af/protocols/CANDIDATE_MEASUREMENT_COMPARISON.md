# Candidate ectopy organization measurements

| Candidate | Strength | Main limitation for this design | Preliminary role |
| --- | --- | --- | --- |
| Count-conditioned short-lag pair fraction | Explicit pair geometry and exact fixed-count null; separates the null mean from event count | Variance and attainable values depend strongly on K; fixed beat lag changes in seconds; global versus block-conditioned null matters | Recommended candidate primary for an uninterrupted five-minute window; not clinically validated |
| Couplet fraction or count | Clinically legible and simple | Can be undefined or nearly always zero at low K; distinguish count from fraction; prior work already used repetitive short-RR proxies | Complementary descriptive measurement only |
| Run-length distribution | Shows bursts and longer organized sequences | Strongly affected by classification errors and run definition; sparse five-minute windows carry little information | Descriptive sensitivity, not a new primary outcome |
| Interectopic interval dispersion | Uses gaps between events | Requires multiple observed intervals and careful boundary censoring; gaps cannot be concatenated | Review only; can be unstable for sparse ectopy |
| Conditional ectopic recurrence | Interpretable short-range conditional rate | Denominator and overlap handling create count dependence; sparse target beats yield high uncertainty | Review with exact count-conditioned reference |
| Time-based pair statistic | Physiologically interpretable lag in seconds | Requires accurate timestamps and explicit variable heart-rate interpretation; clock and gap handling matter | Candidate sensitivity to beat-lag choice |
| Fixed-scale Fano factor | Describes variation in ectopic counts across time bins | Nonstationary intensity and small number of bins confound interpretation; needs prespecified bin widths | Review only; not self-excitation proof |

Prior PAC morphology and pattern work exists; for example a [Europace 2025 conference abstract](https://pmc.ncbi.nlm.nih.gov/articles/PMC12100254/) used 12,660 Holter recordings and 89 automated PAC features, including occurrence patterns and coupling, to form patient clusters. Its patient clustering method is not the same as within-window temporal pair clustering, and its abstract-only status limits assessment. It nevertheless shows that PAC pattern information beyond frequency is not a new idea.

Any eventual primary measure needs a prespecified estimand, source-specific annotation accuracy, minimum-event precision target and independent cohort support. The current review does not rank alternatives using patient associations and does not authorize an ectopic detector.

## Recommendation for investigator review

Recommend **one** candidate primary measurement: the excess short-lag pair fraction at the provisional five-beat lag, restricted to one uninterrupted, valid five-minute sinus-context window with a source-verified target-beat class. With one complete block, the global fixed-K expectation and the block-count-conditioned expectation coincide. Retain the original beat positions and all valid classified non-target beats. This recommendation is based on the transparent definition, count-preserving reference and exact synthetic checks; it is not a ranking by patient association and does not establish clinical reliability.

A complete-window requirement trades simpler interpretation for potentially substantial selection of patients with stable, clean post-conversion rhythm. Investigators must explicitly assess that restriction, the atrial-bigeminy rule, rate variation, the verified target class and an independently justified precision criterion before approval. No minimum K is approved. For a separately prespecified fragmented-window sensitivity, condition the reference on each block's observed K rather than redistributing targets between blocks; preserve the denominator and document that the estimand differs. Do not invent a separate primary biomarker or select a null based on an association.
