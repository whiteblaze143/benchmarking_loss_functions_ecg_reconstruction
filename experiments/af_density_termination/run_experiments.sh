#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python validate_density.py
python run_all.py
python source_audit.py
python summarize.py
python eligibility_details.py
python characterization.py
python figure_density_definition.py
python descriptive_correlations.py
python count_models.py
python author_reference_comparison.py
python annotation_sensitivity.py
python repeat_and_coverage.py
python temporal_models.py
python onset_model_comparison.py
python longest_run_sensitivity.py
python survival_checks.py
python patient_influence.py
python onset_rhythm_sensitivity.py
python incremental_validation.py
python external_validation.py
python external_refit.py
python external_refit.py --longest
python high_burden_checks.py
python figures_core.py
python figures_supplement.py
python fixed_horizon_models.py
python outcome_rhythm_sensitivity.py
python conditional_curves.py
python clinical_packet.py
python clinical_context.py
python clinical_packet.py --supplement
python clinical_context.py --supplement
python protocol_exports.py
python render_chris_summary.py
python tests/verify_outputs.py
