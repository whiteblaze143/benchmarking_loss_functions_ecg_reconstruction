"""Synthetic checks for rhythm boundaries, horizon reconstruction and grouped validation."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
extract=importlib.import_module('02_build_four_cohort_manifests').extract_episodes_from_intervals
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
ipcw=importlib.import_module('01_ipcw_audit_and_reeval').corrected_ipcw_B_numpy


def intervals():
    segs=[(0,100,'nonAF'),(100,120,'AF'),(120,200,'nonAF'),(200,260,'AF'),(260,500,'nonAF')]
    return pd.DataFrame([{'cohort':'SYN','patient':'p','record':'r','start_sec':a,'end_sec':b,'dur_sec':b-a,'rhythm':r} for a,b,r in segs])


def build(iv,W=120,L=10,H=30,unknown=0):
    return extract(iv,lookback_sec=W,landmark_sec=L,horizon_sec=H,max_unk_frac=unknown,compute_denom_bounds=True)


def test_history_excludes_current_episode_and_future():
    iv=intervals();d=build(iv);row=d[d.onset_sec==200].iloc[0]
    assert np.isclose(row.w6h_burden_full_window,20/120)
    assert np.isclose(row.w6h_density,1)
    changed=iv.copy();changed.loc[changed.start_sec==200,'end_sec']=280;changed.loc[changed.start_sec==200,'dur_sec']=80
    changed.loc[changed.start_sec==260,'start_sec']=280;changed.loc[changed.start_sec==280,'dur_sec']=220
    row2=build(changed).query('onset_sec == 200').iloc[0]
    assert row2.w6h_burden_full_window==row.w6h_burden_full_window
    assert row2.w6h_density==row.w6h_density


def test_zero_burden_undefined_and_recording_boundary_excluded():
    d=build(intervals(),W=60)
    row=d[d.onset_sec==200].iloc[0]
    assert row.w6h_burden_full_window==0 and pd.isna(row.w6h_density)
    assert build(intervals(),W=120).onset_sec.tolist()==[200]


def test_unknown_coverage_and_gap_are_not_treated_as_nonaf():
    iv=intervals();iv.loc[len(iv)]=dict(cohort='SYN',patient='p',record='r',start_sec=190,end_sec=200,dur_sec=10,rhythm='unknown')
    iv.loc[iv.start_sec==120,'end_sec']=190;iv.loc[iv.start_sec==120,'dur_sec']=70
    # Unknown immediately before onset makes onset itself unobserved.
    observed=build(iv,unknown=.5)
    assert observed.empty or 200 not in observed.onset_sec.tolist()
    iv=intervals();iv.loc[iv.start_sec==120,'end_sec']=180;iv.loc[iv.start_sec==120,'dur_sec']=60
    iv.loc[len(iv)]=dict(cohort='SYN',patient='p',record='r',start_sec=180,end_sec=190,dur_sec=10,rhythm='unknown')
    iv.loc[len(iv)]=dict(cohort='SYN',patient='p',record='r',start_sec=190,end_sec=200,dur_sec=10,rhythm='nonAF')
    observed=build(iv)
    assert observed.empty or 200 not in observed.onset_sec.tolist()
    relaxed=build(iv,unknown=.1).query('onset_sec == 200').iloc[0]
    assert np.isclose(relaxed.historical_unknown_fraction,10/120)


def test_landmark_and_horizon_are_rebuilt():
    iv=intervals()
    assert 100 in build(iv,W=60,L=10).onset_sec.tolist()
    assert 100 not in build(iv,W=60,L=30).onset_sec.tolist()
    at30=build(iv,W=120,L=10,H=30).query('onset_sec == 200').iloc[0]
    at50=build(iv,W=120,L=10,H=50).query('onset_sec == 200').iloc[0]
    assert not at30.event_60m and at50.event_60m
    assert at30.remaining_sec==50


def test_censoring_weights_use_untruncated_time():
    _,y,w=ipcw(np.array([2.,5.,20.]),np.array([1,0,0]),horizon=10.)
    assert y.tolist()==[1.,0.,0.]
    assert np.allclose(w,[1.,0.,2.])


def test_grouped_folds_never_share_patients():
    groups=np.repeat(np.arange(8),3)
    for tr,te in GroupKFold(n_splits=4).split(np.zeros(len(groups)),groups=groups):
        assert set(groups[tr]).isdisjoint(groups[te])


def test_prior_outcome_is_available_only_after_resolution():
    d=build(intervals(),W=60,L=10,H=30).sort_values('onset_sec')
    first=d[d.onset_sec==100].iloc[0];second=d[d.onset_sec==200].iloc[0]
    assert first.f4_n_prior_resolved_60m==0
    assert second.f4_n_prior_resolved_60m==1
    assert second.f4_n_prior_term_60m==1


def test_nested_window_intersection_uses_identical_episode_ids():
    frames=[build(intervals(),W=w,L=10,H=30).set_index('episode_id',drop=False) for w in [60,100,120]]
    common=sorted(set.intersection(*(set(x.index) for x in frames)))
    assert len(common)==1
    for d in frames:
        assert d.loc[common].episode_id.tolist()==common
        assert d.loc[common].iloc[0].onset_sec==200


def test_censoring_at_horizon_is_known_control():
    _,y,w=ipcw(np.array([10.,10.,11.]),np.array([1,0,0]),horizon=10.)
    assert y.tolist()==[1.,0.,0.]
    assert np.all(w>0)


def test_bounded_bridging_requires_agreeing_adjacent_rhythms():
    sys.path.insert(0,str(ROOT/'experiments/af_density_temporal_scale/scripts'))
    bridge=importlib.import_module('22_agreement_bridging').bridge
    pieces=[(0,10,'nonAF'),(10,20,'unknown'),(20,30,'nonAF'),(30,40,'unknown'),(40,50,'AF'),(50,70,'unknown')]
    iv=pd.DataFrame([{'cohort':'S','patient':'p','record':'r','start_sec':a,'end_sec':b,'dur_sec':b-a,'rhythm':r} for a,b,r in pieces])
    out,n=bridge(iv,10)
    assert n==1
    assert out.sort_values('start_sec').rhythm.tolist()==['nonAF','nonAF','nonAF','unknown','AF','unknown']
    _,n_short=bridge(iv,9)
    assert n_short==0


def test_multiscale_differences_on_synthetic_rhythm_trajectories():
    from density_fast import exact_density
    for short,long in [(1.,6.),(3.,24.),(6.,48.)]:
        duration=short/10
        # Two equal AF runs at the ends of the long window; only the last is in the short window.
        d_long=exact_density([(0.,duration),(long-duration,long)],long)
        d_short=exact_density([(short-duration,short)],short)
        assert np.isclose(d_long,.5)
        assert np.isclose(d_short,1.)
        assert np.isclose(d_short-d_long,.5)


def test_patient_bootstrap_recalculates_brier_on_resampled_patients():
    sys.path.insert(0,str(ROOT/'experiments/af_density_temporal_scale/scripts'))
    pred=importlib.import_module('03_predict_timeframe_sweep')
    event=np.array([1,1,1,1,0,0,0,0]);time=np.where(event==1,1.,20.)
    base=np.full(8,.5);improved=np.where(event==1,.9,.1)
    lo,hi,n=pred.patient_bootstrap_brier_delta(time,event,10.,base,improved,np.arange(8),n_boot=100)
    assert n==100
    assert np.isclose(lo,-.24) and np.isclose(hi,-.24)


def test_nested_selection_never_fits_on_validation_patients(monkeypatch,tmp_path):
    sys.path.insert(0,str(ROOT/'experiments/af_density_temporal_scale/scripts'))
    nested=importlib.import_module('05_nested_window_selection')
    n=30
    frame=pd.DataFrame({'episode_id':[f'e{i}' for i in range(n)],'patient_id':[f'p{i}' for i in range(n)],
                        'remaining_sec':np.where(np.arange(n)%2==0,100.,7200.),
                        'terminated':np.where(np.arange(n)%2==0,1,0)})
    monkeypatch.setattr(nested.pd,'read_parquet',lambda _:frame.copy())
    monkeypatch.setattr(nested,'OUT',tmp_path/'nested.csv')
    def fit(_model,train,_cols,**_kwargs):return set(train.patient_id)
    def predict(train_patients,test):
        assert train_patients.isdisjoint(set(test.patient_id))
        return np.where(test.remaining_sec<3600,.8,.2),None
    monkeypatch.setattr(nested,'fit_model_state',fit)
    monkeypatch.setattr(nested,'predict_model_state',predict)
    nested.main()
    assert len(pd.read_csv(tmp_path/'nested.csv'))==2
    assert len(pd.read_csv(tmp_path/'nested_window_selection_folds.csv'))==10


def test_nested_loco_keeps_heldout_patients_out_of_training(monkeypatch,tmp_path):
    sys.path.insert(0,str(ROOT/'experiments/af_density_temporal_scale/scripts'))
    nested=importlib.import_module('12_nested_loco_selection')
    n=40
    frame=pd.DataFrame({'episode_id':[f'e{i}' for i in range(n)],'patient_id':[f'p{i}' for i in range(n)],
                        'cohort':np.repeat(['IRIDIA','LTAFDB','SHDB','ZENODO'],10),
                        'remaining_sec':np.where(np.arange(n)%2==0,100.,7200.),
                        'terminated':np.where(np.arange(n)%2==0,1,0)})
    monkeypatch.setattr(nested.pd,'read_parquet',lambda _:frame.copy())
    monkeypatch.setattr(nested,'OUT',tmp_path/'nested_loco.csv')
    def fit(_model,train,_cols,**_kwargs):return set(train.patient_id)
    def predict(train_patients,test):
        assert train_patients.isdisjoint(set(test.patient_id))
        return np.where(test.remaining_sec<3600,.8,.2),None
    monkeypatch.setattr(nested,'fit_model_state',fit)
    monkeypatch.setattr(nested,'predict_model_state',predict)
    nested.main()
    assert len(pd.read_csv(tmp_path/'nested_loco.csv'))==10
