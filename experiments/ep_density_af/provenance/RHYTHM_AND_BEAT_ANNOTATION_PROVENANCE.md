# Rhythm and beat provenance — interim

LTAFDB's `.atr` combines reviewed beat classifications with rhythm-change labels and is a candidate source for simultaneous rhythm and atrial-premature analysis. Its `.qrs` annotations have a different, automated meaning and do not classify ectopy. The exact target observation windows, annotation errors, and patient support remain unassessed.

SHDB-AF v1.0.1 has reference rhythm annotations for a subset of records and unaudited QRS detections. The source describes its other rhythm category as unlabeled; it is not confirmed sinus. Prior repository code maps native N to a class named confirmed sinus, a concern recorded in `SHDB_SINUS_LABEL_ALERT.md`. Do not automatically reuse that class for a five-minute sinus outcome.

IRIDIA-AF's authors locate the AF offset at the first subsequent sinus beat. That statement does not itself establish sustained sinus rhythm and valid ectopy labels for a five-minute interval. This distinction is essential when an episode reinitiates quickly or the recording contains noise.

The ENTRENCH-AF stage-2 `_load_beat_times_sec` retains sample times after filtering annotation symbols, but discards the original class. It therefore cannot provide the distinction between atrial and ventricular ectopic beats. Native annotations and provenance are needed. Source documentation has been reviewed; no new individual outcome or joint density–ectopy information was generated.

The source-to-adapter comparison and cohort-specific release gates are detailed in `ADAPTER_TRACE_AND_RELEASE_GATES.md`. It identifies an additional conditional SHDB NOD label concern, with no claim about affected records or results.

A targeted external search found BUT PDB includes selected LTAFDB excerpts with expert P-wave annotations, but inherited QRS types and selected sampling do not establish independent PAC-label accuracy for five-minute post-termination windows. See `LTAFDB_INDEPENDENT_ANNOTATION_SEARCH.md`.

Published-manifest and local annotation/header digest checks, including the absence of the separately published LTAFDB `.qrs` files from the configured directory, are recorded in `RELEASE_IDENTITY_CHECK.md`. No waveform or annotation content was decoded for that check.
