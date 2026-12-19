from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from construct import bridge_short_nonaf
from sustained_endpoint import sustained


def test_bridge_only_known_gaps_shorter_than_threshold():
    s=[(0,10,'AF'),(10,39,'nonAF'),(39,50,'AF'),(50,80,'nonAF'),(80,90,'AF'),(90,100,'unknown'),(100,110,'AF')]
    assert bridge_short_nonaf(s)==[(0,50,'AF'),(50,80,'nonAF'),(80,90,'AF'),(90,100,'unknown'),(100,110,'AF')]


def test_no_bridge_across_missing_time_or_unknown():
    s=[(0,10,'AF'),(11,20,'nonAF'),(20,30,'AF'),(30,40,'unknown'),(40,50,'AF')]
    assert bridge_short_nonaf(s)==s


def test_confirmation_boundary_and_unconfirmed():
    s=[(0,100,'AF'),(100,130,'nonAF'),(130,150,'AF')]
    assert sustained(s,0,0,30)==(100,True,'confirmed_nonAF')
    assert sustained([(0,100,'AF'),(100,120,'nonAF')],0,0,30)==(100,False,'unconfirmed_nonAF')
    assert sustained([(0,100,'AF'),(100,120,'nonAF'),(120,130,'unknown')],0,0,30)==(100,False,'unconfirmed_nonAF')


def test_past_outcome_waits_for_confirmation_and_horizon():
    from prediction import past_outcomes
    seq=[(0,100,'nonAF'),(100,600,'AF'),(600,700,'nonAF'),(700,10000,'AF'),(10000,10100,'nonAF'),(10100,11000,'AF'),(11000,11100,'nonAF')]
    # The 600-second termination is not available at prediction time 620.
    assert past_outcomes(seq,620,620)==(0,0,1)
    assert past_outcomes(seq,660,660)==(1,0,0)
    # Ongoing index episodes are excluded from their own prior count.
    term,nonterm,unresolved=past_outcomes(seq,10100,10460)
    assert term==1 and nonterm==1 and unresolved==0


def test_reconstruction_is_idempotent():
    s=[(0,10,'AF'),(10,20,'nonAF'),(20,30,'AF'),(30,55,'nonAF'),(55,70,'AF'),(70,100,'nonAF')]
    once=bridge_short_nonaf(s)
    assert bridge_short_nonaf(once)==once


def test_prediction_script_imports_in_clean_interpreter():
    import os,subprocess
    root=Path(__file__).resolve().parents[3]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-c','import sys;sys.path.insert(0,"experiments/af_endpoint_clinical_validity/scripts");import prediction'],cwd=root,env=env,capture_output=True,text=True)
    assert p.returncode==0,p.stderr
