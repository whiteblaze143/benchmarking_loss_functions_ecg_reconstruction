# Exact null reconciliation — interim

`ANALYTIC_NULL_RECONCILIATION.csv` calculates the exact mean and variance for one uninterrupted equally eligible block. For graph edge count M, a uniformly selected K-subset includes each edge with probability (K)_2/(N)_2. The second moment separates pairs of edges sharing one vertex from disjoint pairs, using inclusion probabilities (K)_3/(N)_3 and (K)_4/(N)_4. A separate exhaustive short-sequence test checks both moments.

For N=300 and L=5, the exact expected Q is 0.03311. The exact null standard deviation is approximately 0.0560 at K=5, 0.0260 at K=10 and 0.0122 at K=20. These are null-distribution spreads, not confidence intervals, clinical repeatability estimates, or evidence for a clinical cutoff.

At N=300 and K=2, the original fixed-seed 1,000-draw simulation produced 52 nonzero pairs versus an exact null expectation of approximately 33.1, and an empirical SD of 0.222 versus exact SD 0.179. This discrepancy is retained; it illustrates the instability of the short Monte Carlo run for a rare event. The analytic result does not require dropping or replacing the original draw. Multiple settings were inspected, so this observation must not be treated as a standalone discovery.

A minimum ectopic count cannot yet be justified: it requires a prespecified clinically meaningful precision target, annotation-error model, and assessment of block-specific and nonstationary rates. The initial simulation's missing-event perturbation removes the earliest event and its adjacent-pair alternative inserts one pair; neither is a validated physiological or annotation-error model.

The synthetic suite now covers excluded rhythm blocks and a classified non-target ventricular beat without compressing its original position. It also illustrates that two identical beat-index patterns can have different elapsed-time spacing, so the beat-lag metric must not be reported as a fixed-time clustering measure. These are implementation checks, not real annotation validation. Eleven synthetic tests passed on the current code.

An explicit two-block example verifies the distinction between nulls: with one ectopic event fixed in each two-beat block, a within-block placement cannot yield an ectopic pair, while the current global count-preserving null has expected Q=1/3. Thus a negative excess can arise solely from the difference between global and block-conditioned allocation.

A separate block-count-conditioned expectation has now been implemented and tested against exhaustive placements for a small two-block sequence. It changes the null question and should be considered a candidate sensitivity rather than selected based on patient data. Twelve synthetic tests pass.

The exact moments were additionally checked against direct enumeration for every N=3–9, K=2–N and lag=1–N−1, using a separate pair-counting implementation. The current synthetic test suite has 14 passing tests. This strengthens the finite combinatorial calculation; it does not validate clinical assumptions.

Additional synthetic checks distinguish an unclassified position retained on the beat clock from a beat missing entirely. Naive deletion can turn events two positions apart into an apparent adjacent pair; an explicit block boundary prevents that pair. The function cannot detect a missed QRS or infer block boundaries from beat indices. Invalid reused block identifiers now fail even when fewer than two ectopic beats make the statistic undefined. These tests establish implementation behavior, not patient annotation sensitivity.
