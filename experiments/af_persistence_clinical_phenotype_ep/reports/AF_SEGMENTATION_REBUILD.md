# AF occupancy, merged periods, and prospective termination confirmation

The rebuild applies confirmed non-AF interruption thresholds of 0, 5, 10, 15, 30, 60, and 120 seconds. A recurrence at the threshold merges into the same period. Unknown rhythm or a discontinuity breaks the merge. At 120 seconds, the four-cohort count fell from 6,379 source AF runs to 2,726 merged periods. Across every threshold, measured AF occupancy stayed at 13,713,244 seconds. Merged calendar time equals measured AF plus the summed duration of bridged interruptions.

For survival estimation, an observed event is dated to the first non-AF boundary once it is confirmed. Prior outcomes enter history only when the confirmation time is available. If observed non-AF ends at or before the confirmation boundary, the pending event is censored. A six-minute landmark is eligible while observed in AF. These choices are explicit sensitivity definitions and change the set of episodes as the threshold changes.

The 48-hour burden-adjusted density hazard ratio per 0.1 higher density was 0.882 at zero gap. At a 120-second bridge it was 0.860 using original occupancy and 0.856 using bridged periods. Those fits used 163 and 119 episodes, respectively, at the zero and 120-second thresholds.

For strict six-hour history, the hazard ratio per one-unit increase in log(1 + previous duration in minutes) was 0.890 for source runs. It was 0.900 at 15 seconds and 0.930 at 120 seconds, with the latter interval spanning 0.859 to 1.006. The pure confirmed non-AF recovery restriction gave estimates of 0.882, 0.896, and 0.935. These are exploratory penalized models across changing risk sets. The results include recovery, duration-by-recovery, and matching burden and density adjustments.

Synthetic checks cover short and exact-threshold recurrence, recording end and unknown rhythm before confirmation, and prediction during a pending interruption. The analysis tracks a separate lower-bound duration for partially observed prior periods. Within-patient fits, nonlinear and clinical medication adjustments, and frailty validation remain pending.
