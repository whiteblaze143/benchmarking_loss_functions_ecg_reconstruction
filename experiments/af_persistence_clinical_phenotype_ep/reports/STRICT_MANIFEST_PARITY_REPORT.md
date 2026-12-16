# Strict six-hour historical manifest parity

The frozen parent multiday manifest was compared against the strict gap-10-second extension manifest read by Audit V2. The audit declared a single locked episode definition for this comparison. It joined on cohort, patient, recording and exact onset seconds without rounding. Both key sets were unique, all 734 episodes paired and neither side had unmatched rows. The aggregate CSV is the full field-level record for the 19 mapped fields. Raw episode records were kept local.

Six-hour density and burden agreed exactly, including their missingness. Observed duration, remaining follow-up, event and censoring flags also agreed. Prior resolved outcomes differed on 337 episodes (maximum difference 13), prior terminations on 284 (maximum 12), and prior nonterminations on 222 (maximum 3). Overall parity failed. The historical no-op assertion did not establish either agreement or disagreement.

This checkpoint compares already generated manifests. It has not yet integrated the checker into a replacement feature generator, audited native-clock provenance, compared censoring reasons or reconciled the sequential history algorithms and downstream prediction. The known-answer test deliberately corrupts density and verifies detection.

## Prior history reconciliation

The extension adds history after filtering its eligible manifest. The multiday generator instead accumulates prior known-onset runs exceeding six minutes even where the earlier run lacks eligible historical coverage. Both implementations query availability at the current six-minute landmark. The independent replay uses the observed offset for a positive and prior landmark plus 60 minutes for a resolved negative. It matched all three locked history counts on all 734 episodes. The expanded counts in this comparison come from the frozen parent generator.

Expanded history added resolved observations for 337 episodes and reduced zero-history episodes from 233 to 181. LTAFDB contributed 1,474 of the 1,818 summed count increments across target episodes. These increments can reuse the same prior episode across several targets. The paired prediction effects for A3 and A5 and independent expanded-history replay remain open.
