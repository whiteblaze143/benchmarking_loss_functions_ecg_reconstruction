"""Schema-only separation contract; does not read files or calculate patient results."""

EXPOSURE_FIELDS = frozenset({'patient_key', 'episode_key', 'history_coverage', 'density_defined',
                             'density', 'burden', 'onset_time'})
PHYSIOLOGY_FIELDS = frozenset({'patient_key', 'episode_key', 'sinus_coverage', 'beat_label_valid',
                               'ectopic_count', 'clustering', 'offset_time'})


def validate_schemas(exposure_columns, physiology_columns):
    """Reject mixed domains; keys are shared for a later authorized custodian join."""
    ex, ph = set(exposure_columns), set(physiology_columns)
    keys = {'patient_key', 'episode_key'}
    if not keys <= ex or not keys <= ph:
        raise ValueError('Both separate tables require patient and episode keys')
    if ex - EXPOSURE_FIELDS or ph - PHYSIOLOGY_FIELDS:
        raise ValueError('Unrecognized or mixed-domain columns require protocol review')
    return True
