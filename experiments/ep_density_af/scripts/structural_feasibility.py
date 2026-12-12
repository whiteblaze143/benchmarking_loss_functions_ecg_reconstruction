"""Synthetic-tested aggregate flow, awaiting investigator approval for patient use.

Requires pre-adjudicated flags; never reads files or releases row-level data.
Aggregates still require independent disclosure review.
"""
from collections import Counter

STAGES = ('known_onset', 'verified_offset', 'minimum_duration',
          'complete_history', 'valid_sinus_window')
VALID_STATUS = {'pass', 'fail', 'unknown'}


def _count(rows):
    return {'patients': len({r['patient_key'] for r in rows}),
            'recordings': len({r['record_key'] for r in rows}),
            'opportunities': len(rows)}


def structural_flow(roster, opportunities):
    """Aggregate a validated source roster and sequential opportunity flow.

    Counts are based on supplied flags, not inferred from observations. A
    record without candidate opportunities remains in the source roster.
    Cohort and record keys must be globally unique and patient linkage verified.
    """
    records, patient_cohorts = {}, {}
    for record in roster:
        if set(record) != {'patient_key', 'record_key', 'cohort', 'source_qualified'}:
            raise ValueError('Unexpected source roster fields')
        patient, key, cohort = (record[f] for f in ('patient_key', 'record_key', 'cohort'))
        if any(not isinstance(x, str) or not x for x in (patient, key, cohort)):
            raise ValueError('Keys and cohort must be nonempty strings')
        if key in records or type(record['source_qualified']) is not bool:
            raise ValueError('Record keys must be unique and source qualification boolean')
        if patient_cohorts.setdefault(patient, cohort) != cohort:
            raise ValueError('Patient key appears in multiple cohorts')
        records[key] = record
    seen = set()
    for row in opportunities:
        if set(row) != {'patient_key', 'record_key', 'episode_key', 'cohort'} | set(STAGES):
            raise ValueError('Unexpected opportunity fields')
        key = (row['patient_key'], row['episode_key'])
        if any(not isinstance(x, str) or not x for x in key) or key in seen:
            raise ValueError('Episode keys must be nonempty and unique within patient')
        seen.add(key)
        record = records.get(row['record_key'])
        if record is None or record['patient_key'] != row['patient_key'] or record['cohort'] != row['cohort']:
            raise ValueError('Opportunity does not match source roster')
        if any(row[stage] not in VALID_STATUS for stage in STAGES):
            raise ValueError('Stage status must be pass, fail or unknown')
    qualified_records = [r for r in roster if r['source_qualified']]
    current = [r for r in opportunities if records[r['record_key']]['source_qualified']]
    result = {'source_roster': {'patients': len({r['patient_key'] for r in roster}),
                                'recordings': len(roster)},
              'qualified_sources': {'patients': len({r['patient_key'] for r in qualified_records}),
                                    'recordings': len(qualified_records)},
              'source_qualified_opportunities': _count(current), 'stages': {}}
    for stage in STAGES:
        before = current
        excluded = Counter(r[stage] for r in before if r[stage] != 'pass')
        current = [r for r in before if r[stage] == 'pass']
        result['stages'][stage] = {'remaining': _count(current),
                                   'first_failure': excluded['fail'],
                                   'first_unknown': excluded['unknown']}
    return result
