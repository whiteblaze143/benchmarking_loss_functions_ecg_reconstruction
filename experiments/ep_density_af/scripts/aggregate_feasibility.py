"""Future custodian-only aggregate calculations; never loads data or writes files.

Do not run on patient data without investigator approval. Inputs should be
separately produced using frozen eligibility definitions. Outputs are not
privacy-reviewed and must not be released without disclosure review.
"""
from collections import Counter, defaultdict
from math import isfinite


def _check(rows, columns, flags):
    seen = set()
    patient_cohorts = {}
    for row in rows:
        if set(row) != columns:
            raise ValueError('Unexpected or missing columns')
        key = (row['patient_key'], row['episode_key'])
        if any(not isinstance(x, str) or not x for x in key) or key in seen:
            raise ValueError('Patient and episode keys must be nonempty and unique')
        seen.add(key)
        if not isinstance(row['cohort'], str) or not row['cohort']:
            raise ValueError('Cohort is required')
        previous = patient_cohorts.setdefault(row['patient_key'], row['cohort'])
        if previous != row['cohort']:
            raise ValueError('Patient key must refer to one cohort')
        if any(type(row[f]) is not bool for f in flags):
            raise ValueError('Eligibility flags must be boolean')
    return seen


def _summary(rows):
    counts = Counter(r['patient_key'] for r in rows)
    return {'windows': len(rows), 'patients': len(counts),
            'patients_with_repeated_windows': sum(n >= 2 for n in counts.values()),
            'maximum_windows_per_patient': max(counts.values(), default=0),
            'largest_patient_window_share': max(counts.values(), default=0) / len(rows) if rows else None}


def exposure_support(rows, variation_threshold):
    """Aggregate exposure support; density values never leave this function.

    Threshold is a prespecified minimum observed within-patient range, not an
    empirically chosen cutoff. A range is measurable only with two values.
    """
    if isinstance(variation_threshold, bool) or not isinstance(variation_threshold, (int, float)) or not isfinite(variation_threshold) or variation_threshold <= 0:
        raise ValueError('A finite positive prespecified variation threshold is required')
    flags = {'history_complete', 'density_defined'}
    _check(rows, {'patient_key', 'episode_key', 'cohort', 'history_complete', 'density_defined', 'density'}, flags)
    values = defaultdict(list)
    eligible = []
    for r in rows:
        d = r['density']
        if r['density_defined']:
            if isinstance(d, bool) or not isinstance(d, (int, float)) or not isfinite(d):
                raise ValueError('Defined density must be finite')
        elif d is not None:
            raise ValueError('Undefined density must be None')
        if r['history_complete'] and r['density_defined']:
            eligible.append(r)
            values[r['patient_key']].append(d)
    result = _summary(eligible)
    result.update({'patients_with_two_density_values': sum(len(v) >= 2 for v in values.values()),
                   'patients_with_prespecified_density_variation': sum(len(v) >= 2 and max(v) - min(v) >= variation_threshold for v in values.values())})
    return result


def physiology_support(rows):
    """Aggregate physiological eligibility only; no clustering values accepted."""
    flags = {'sinus_window_valid', 'beat_labels_valid', 'ectopic_count_requirement_met'}
    _check(rows, {'patient_key', 'episode_key', 'cohort'} | flags, flags)
    stages = [rows, [r for r in rows if r['sinus_window_valid']],
              [r for r in rows if r['sinus_window_valid'] and r['beat_labels_valid']],
              [r for r in rows if all(r[f] for f in flags)]]
    return dict(zip(('candidate_windows', 'valid_sinus', 'valid_beat_labels', 'count_requirement_met'), map(_summary, stages)))


def combined_eligibility(exposure_flags, physiology_flags):
    """Private custodian intersection of flags, never density or ectopy values.

    The analyst must assess whether even aggregate outputs are disclosive.
    """
    ef = {'history_complete', 'density_defined'}
    pf = {'sinus_window_valid', 'beat_labels_valid', 'ectopic_count_requirement_met'}
    _check(exposure_flags, {'patient_key', 'episode_key', 'cohort'} | ef, ef)
    _check(physiology_flags, {'patient_key', 'episode_key', 'cohort'} | pf, pf)
    lookup = {(r['patient_key'], r['episode_key']): r for r in physiology_flags}
    matched, eligible = [], []
    for e in exposure_flags:
        p = lookup.get((e['patient_key'], e['episode_key']))
        if p is None:
            continue
        if e['cohort'] != p['cohort']:
            raise ValueError('Cohort disagreement for matched window')
        matched.append(e)
        if all(e[f] for f in ef) and all(p[f] for f in pf):
            eligible.append(e)
    return {'matched_windows': _summary(matched), 'fully_eligible': _summary(eligible),
            'fully_eligible_cohorts': len({r['cohort'] for r in eligible}),
            'exposure_only_windows': len(exposure_flags) - len(matched),
            'physiology_only_windows': len(physiology_flags) - len(matched)}
