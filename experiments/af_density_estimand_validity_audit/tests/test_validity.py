"""Independent synthetic checks for interval precedence, censoring and density."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from annotation_audit import partition
from sustained_endpoint import sustained
from density_validation import independent_density


def test_short_nonaf_is_not_confirmed():
    seq=[(0,100,'AF'),(100,105,'nonAF'),(105,200,'AF'),(200,300,'nonAF')]
    assert sustained(seq,0,0,0)==(100,True,'confirmed_nonAF')
    assert sustained(seq,0,0,10)==(200,True,'confirmed_nonAF')


def test_unconfirmed_interval_and_unknown_censor():
    assert sustained([(0,100,'AF'),(100,105,'nonAF'),(105,120,'unknown')],0,0,10)==(100,False,'unconfirmed_nonAF')
    assert sustained([(0,100,'AF'),(100,120,'unknown')],0,0,10)==(100,False,'unknown')
    assert sustained([(0,100,'AF')],0,0,10)==(100,False,'recording_end')
    assert sustained([(0,100,'AF'),(100,110,'nonAF')],0,0,10)==(100,True,'confirmed_nonAF')


def test_unknown_af_precedence_and_uncovered():
    raw=pd.DataFrame({'start_sec':[0,4,8],'end_sec':[4,6,10],'rhythm':['nonAF','unknown','nonAF']})
    af=pd.DataFrame({'onset_sec':[3],'offset_sec':[7],'boundary_censored_end':[False]})
    standard,stats=partition(raw,af,False);conservative,_=partition(raw,af,True)
    assert stats['unknown_af_overlap_sec']==2 and stats['raw_gap_sec']==2
    assert any(a<=4 and b>=6 and r=='AF' for a,b,r in standard)
    assert any(a<=4 and b>=6 and r=='unknown' for a,b,r in conservative)
    assert any(a<=7 and b>=8 and r=='unknown' for a,b,r in conservative)


def test_density_undefined_and_invariance():
    assert np.isnan(independent_density([],100));assert np.isnan(independent_density([(0,100)],100))
    assert independent_density([(0,10)],100)==pytest.approx(1)
    assert independent_density([(0,10),(90,100)],100)==pytest.approx(.5,abs=1e-8)
    assert independent_density([(10,20),(60,70)],100)==pytest.approx(independent_density([(30,40),(80,90)],100))


def test_retained_stage_one_population_and_marker_arithmetic():
    base=Path(__file__).resolve().parents[1]/'results';z=pd.read_csv(base/'unknown_precedence_eligibility.csv').iloc[0]
    assert z.af_precedence_episodes==618 and z.unknown_precedence_episodes==618 and z.common==618
    markers=pd.read_csv(base/'ltafdb_termination_marker_matching.csv');assert (markers.reference_markers==markers.matched+markers.unmatched_reference).all();assert markers.matched.is_monotonic_increasing


def test_prior_outcomes_use_only_available_history():
    from prior_history import augment
    seq=[(0,100,'nonAF'),(100,600,'AF'),(600,1000,'nonAF'),(1000,5000,'AF'),(5000,5200,'nonAF'),(5200,5900,'AF'),(5900,6000,'nonAF'),(6000,6500,'AF'),(6500,7000,'nonAF')]
    d=pd.DataFrame([dict(cohort='C',recording_id='C:r',onset_sec=5200)])
    z=augment(d,{('C','C:r'):seq}).iloc[0]
    assert z.new_term==1 and z.new_nonterm==1 and z.new_resolved==2
    assert z.new_recent_available==1 and z.new_recent_outcome==0
