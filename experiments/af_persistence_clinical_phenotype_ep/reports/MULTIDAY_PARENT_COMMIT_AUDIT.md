# Parent audit, Phase 0 checkpoint

Parent: ae2d6b33187305cf3c81c572f72250770ca7ecf9. The remote parent branch matched this revision at kickoff. The complete parent multiday SHA256SUMS manifest passed from its experiment directory.

Study B validation was traced to the actual fit loop in the parent 02_matched_window_associations_and_baseline.py. It uses StratifiedGroupKFold with patient groups. The LOCO label was selected separately from cohort availability. The versioned aggregate correction preserves original values and labels and records the split used. A new external evaluation still requires a cohort holdout fit and evaluation.

The parent 01_multiday_eligibility_and_features.py parity check uses an unconditional assertion clause. Its apparent success cannot establish agreement of density by episode. Replace it with duplicate-safe joined comparisons and quantify observed discrepancies before any claim of parity.

Further audit work includes cohort-macro uncertainty, censoring, matched populations, chronological burden, outcome history, clustered covariance and participant-linked output review. Clinical and electrophysiological analyses remain pending.
