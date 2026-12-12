import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from structural_feasibility import STAGES, structural_flow


def record(p, r, qualified=True):
    return dict(patient_key=p, record_key=r, cohort='A', source_qualified=qualified)


def episode(p, r, e, **changes):
    row = dict(patient_key=p, record_key=r, episode_key=e, cohort='A',
               **{s: 'pass' for s in STAGES})
    row.update(changes)
    return row


def test_roster_includes_records_without_opportunities_and_flow_counts_patients():
    roster = [record('p1','r1'), record('p1','r2'), record('p2','r3'), record('p3','r4',False)]
    windows = [episode('p1','r1','e1'), episode('p1','r2','e2',complete_history='unknown'),
               episode('p2','r3','e3',verified_offset='fail'), episode('p3','r4','e4')]
    out = structural_flow(roster, windows)
    assert out['source_roster'] == {'patients': 3, 'recordings': 4}
    assert out['qualified_sources'] == {'patients': 2, 'recordings': 3}
    assert out['source_qualified_opportunities']['opportunities'] == 3
    assert out['stages']['verified_offset']['first_failure'] == 1
    assert out['stages']['complete_history']['first_unknown'] == 1
    assert out['stages']['valid_sinus_window']['remaining'] == {'patients': 1, 'recordings': 1, 'opportunities': 1}
    assert structural_flow([record('p1','r1')], [])['qualified_sources']['recordings'] == 1


def test_rejects_mixed_data_duplicate_ids_and_missing_status():
    r = [record('p1','r1')]
    with pytest.raises(ValueError): structural_flow(r, [episode('p1','r1','e1',density=.4)])
    with pytest.raises(ValueError): structural_flow(r, [episode('p1','r1','e1'), episode('p1','r1','e1')])
    with pytest.raises(ValueError): structural_flow(r, [episode('p2','r1','e1')])
    with pytest.raises(ValueError): structural_flow(r, [episode('p1','r1','e1',known_onset=None)])
