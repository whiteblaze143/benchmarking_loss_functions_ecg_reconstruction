"""Constructed examples only; these tests contain no patient observations."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from aggregate_feasibility import combined_eligibility, exposure_support, physiology_support


def ex(patient, episode, density, history=True, cohort='A'):
    return dict(patient_key=patient, episode_key=episode, cohort=cohort,
                history_complete=history, density_defined=density is not None, density=density)


def ph(patient, episode, sinus=True, labels=True, count=True, cohort='A'):
    return dict(patient_key=patient, episode_key=episode, cohort=cohort,
                sinus_window_valid=sinus, beat_labels_valid=labels,
                ectopic_count_requirement_met=count)


def flags(rows):
    return [{k: v for k, v in row.items() if k != 'density'} for row in rows]


def test_exposure_support_counts_patients_and_requires_eligible_history():
    rows = [ex('p1', 'e1', .1), ex('p1', 'e2', .4),
            ex('p2', 'e3', .2), ex('p2', 'e4', .9, history=False), ex('p3', 'e5', None)]
    out = exposure_support(rows, .2)
    assert out == {'windows': 3, 'patients': 2, 'patients_with_repeated_windows': 1,
                   'maximum_windows_per_patient': 2, 'largest_patient_window_share': 2/3,
                   'patients_with_two_density_values': 1, 'patients_with_prespecified_density_variation': 1}
    assert exposure_support(rows, .5)['patients_with_prespecified_density_variation'] == 0


def test_separate_and_matched_support_with_unmatched_and_repeated_windows():
    e = [ex('p1', 'e1', .1), ex('p1', 'e2', .2), ex('p2', 'e3', .3), ex('p3', 'e4', None)]
    p = [ph('p1', 'e1'), ph('p1', 'e2'), ph('p2', 'e3', count=False), ph('p4', 'e5')]
    assert physiology_support(p)['count_requirement_met']['patients'] == 2
    out = combined_eligibility(flags(e), p)
    assert out['matched_windows']['windows'] == 3
    assert out['fully_eligible']['windows'] == 2
    assert out['fully_eligible']['patients'] == 1
    assert out['fully_eligible']['patients_with_repeated_windows'] == 1
    assert out['exposure_only_windows'] == out['physiology_only_windows'] == 1


def test_empty_support_is_defined():
    assert exposure_support([], .1)['largest_patient_window_share'] is None
    assert combined_eligibility([], [])['fully_eligible_cohorts'] == 0


def test_rejects_mixed_data_duplicates_bad_types_and_mismatched_cohorts():
    e = [ex('p1', 'e1', .1)]
    with pytest.raises(ValueError):
        combined_eligibility(e, [ph('p1', 'e1')])  # Density cannot enter flag-only intersection.
    with pytest.raises(ValueError):
        physiology_support([ph('p1', 'e1'), ph('p1', 'e1')])
    with pytest.raises(ValueError):
        physiology_support([ph('p1', 'e1', count=1)])
    with pytest.raises(ValueError):
        combined_eligibility(flags(e), [ph('p1', 'e1', cohort='B')])
    with pytest.raises(ValueError):
        exposure_support(e, 0)
    with pytest.raises(ValueError):
        physiology_support([ph('p1', 'e1', cohort='A'), ph('p1', 'e2', cohort='B')])
