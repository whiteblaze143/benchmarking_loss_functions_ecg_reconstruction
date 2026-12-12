# Annotation codebook — unresolved clinical mapping

**Status: NOT RELEASED for patient analysis.** Sources: [Zenodo v6 record 23921320](https://zenodo.org/records/23921320), retained release metadata and the local structural inventory described in SOURCE_FIELD_REGISTRY.md.

The release describes AF annotations as beat-to-beat. It states that automatic AF detection was reviewed and corrected by medical specialists, and that annotations were further reviewed and refined in v6. The inspected arrays contain codes 0 and 1, and a NaN in at least one record. Neither this observed set nor array length proves which code denotes AF, what NaN means, whether 0 is explicitly adjudicated non-AF, or which adjacent beat interval a label describes. No code-to-rhythm mapping is authorized from this evidence.

The source documents ECG gaps filled with NaN, and separately warns of noise and electrode-contact loss without detected R peaks. It does not establish the rhythm validity of finite noisy segments, all long RR intervals, recording edges, or whether AF and atrial flutter are separated. Nominal 500 Hz does not establish the actual device clock's accuracy. QRS index origin is unconfirmed. Source documentation notes that sampling frequencies can vary slightly.

Before releasing an adapter for real records, obtain source documentation or author clarification on: (1) exact 0, 1 and NaN meanings and whether non-AF and flutter are distinguished; (2) interval orientation and transition timing; (3) index base and units; (4) validity before the first and after the last QRS; (5) how noisy/contact-loss periods and long interbeat intervals are annotated; (6) location and semantics of any quality mask; (7) effective sampling rate, clock discontinuities and the significance of start-day/time fields. Do not infer these answers from label prevalence.

All unverified source-specific decisions remain unresolved. In particular, a file with finite ECG and a label is not automatically a continuously adjudicated rhythm interval.
