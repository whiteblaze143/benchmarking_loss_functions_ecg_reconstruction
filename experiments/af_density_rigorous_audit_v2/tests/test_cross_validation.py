"""Additional mathematical tests for the supplied implementation."""
from pathlib import Path
import sys
import numpy as np
import pytest
from af_audit.metrics import charitos_density_and_aggregation_exact
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/af_density_termination'))
from density_fast import exact_density


def test_sparsity_boundary_is_not_continuous():
    # User-supplied G convention sets G(0)=0, but a single tiny run has D=1.
    at_zero=charitos_density_and_aggregation_exact([],1.)
    low=charitos_density_and_aggregation_exact([(0.,1e-8)],1.)
    assert at_zero['aggregation_G']==0.
    assert low['density']==pytest.approx(1.)
    assert low['aggregation_G']>0.99


def test_density_matches_existing_implementation():
    rng=np.random.default_rng(20261219)
    for _ in range(50):
        n=int(rng.integers(1,8));dur=rng.uniform(.01,10,n);gaps=rng.uniform(.01,10,n+1);starts=gaps[0]+np.r_[0.,np.cumsum(dur[:-1]+gaps[1:-1])];iv=list(zip(starts,starts+dur));T=float(dur.sum()+gaps.sum())
        assert charitos_density_and_aggregation_exact(iv,T)['density']==pytest.approx(exact_density(iv,T),abs=1e-7)


def test_ipcw_horizon_tie_uses_censoring_left_limit_for_censor_at_horizon():
    from af_audit.metrics import compute_ipcw_binary
    times=np.array([20.,60.,60.,90.]);events=np.array([1,1,0,0]);y,w=compute_ipcw_binary(times,events,60.)
    assert y.tolist()==[1.,1.,0.,0.]
    # A subject observed without event up to the exact horizon uses G(h-).
    assert w[2]==pytest.approx(1.)
    assert w[3]==pytest.approx(1.5)


def _record(rows):
    import pandas as pd
    from af_audit.loaders import RecordingRecord
    return RecordingRecord('IRIDIA-AF','r','p',float(rows[-1][1]),pd.DataFrame(rows,columns=['start_s','end_s','state']))


def test_episode_requires_observed_onset_and_known_history():
    from run_real_data_audit import build_episode_table
    rec=_record([(0.,100.,'NON_AF'),(100.,200.,'UNKNOWN'),(200.,21600.,'NON_AF'),(21600.,22400.,'AF'),(22400.,22500.,'NON_AF')])
    assert build_episode_table([rec]).empty
    rec=_record([(0.,21600.,'NON_AF'),(21600.,21700.,'UNKNOWN'),(21700.,22500.,'AF'),(22500.,22600.,'NON_AF')])
    assert build_episode_table([rec]).empty


def test_whole_trajectory_requires_sustained_confirmation():
    from run_real_data_audit import build_episode_table
    rec=_record([(0.,21600.,'NON_AF'),(21600.,22300.,'AF'),(22300.,22310.,'NON_AF')])
    d=build_episode_table([rec],tau_s=30.,seg_mode='whole_trajectory')
    assert len(d)==1 and d.terminated.iloc[0]==0 and d.censor_reason.iloc[0]=='EOF_BEFORE_CONFIRM'


def test_frozen_endpoint_keeps_original_eligible_onsets():
    from run_real_data_audit import build_episode_table
    rec=_record([(0.,21600.,'NON_AF'),(21600.,21800.,'AF'),(21800.,21810.,'NON_AF'),(21810.,22500.,'AF'),(22500.,22600.,'NON_AF')])
    d=build_episode_table([rec],tau_s=30.,seg_mode='frozen_endpoint')
    assert len(d)==1 and d.onset_s.iloc[0]==21810.


def test_past_mean_does_not_cross_recordings_without_chronology():
    from run_real_data_audit import build_episode_table
    rows=[(0.,1000.,'NON_AF'),(1000.,1600.,'AF'),(1600.,21600.,'NON_AF'),(21600.,22200.,'AF'),(22200.,23200.,'NON_AF'),(23200.,23800.,'AF'),(23800.,25000.,'NON_AF')]
    a=_record(rows);b=_record(rows);a.record_id='record_a';b.record_id='record_b'
    d=build_episode_table([a,b]);assert len(d)==4
    for _,g in d.groupby('record_id'):
        assert np.isnan(g.iloc[0].density_10_past_mean)
        assert np.isfinite(g.iloc[1].density_10_past_mean)


def test_iridia_actual_chunk_lengths_and_calibration_precedence():
    import pandas as pd
    from af_audit.loaders import iridia_absolute_seconds,overlay_unknown
    assert iridia_absolute_seconds(1,400,[17279800,1000],200.)==86399.+2.
    with pytest.raises(IndexError):iridia_absolute_seconds(2,0,[17279800,1000],200.)
    a=pd.DataFrame([(0.,20.,'NON_AF'),(20.,80.,'AF'),(80.,100.,'NON_AF')],columns=['start_s','end_s','state'])
    out=overlay_unknown(a,[(30.,40.)],100.)
    assert out.values.tolist()==[[0.,20.,'NON_AF'],[20.,30.,'AF'],[30.,40.,'UNKNOWN'],[40.,80.,'AF'],[80.,100.,'NON_AF']]


def test_ipcw_brier_reports_standard_not_only_normalized():
    from af_audit.metrics import weighted_brier_and_calibration
    y=np.array([1.,0.,np.nan]);p=np.array([.8,.2,.5]);w=np.array([1.,1.,0.]);r=weighted_brier_and_calibration(y,p,w)
    assert r['ipcw_brier']==pytest.approx(.08/3.)
    assert r['ipcw_brier_normalized']==pytest.approx(.04)


def test_patient_stratified_model_clusters_by_patient():
    import pandas as pd
    from lifelines import CoxPHFitter
    from run_real_data_audit import _fit_cox
    rng=np.random.default_rng(33);n=40
    d=pd.DataFrame({'patient_id':np.repeat(np.arange(n),2),'resid_s':rng.uniform(1,30,2*n),'terminated':np.ones(2*n,dtype=int),'density_10':rng.normal(size=2*n),'burden_10':rng.normal(size=2*n)})
    actual=_fit_cox(d,['density_10','burden_10'],strata=['patient_id'],cluster_col='patient_id').set_index('term')
    ref=d.copy();ref['cluster_copy']=ref.patient_id;model=CoxPHFitter(penalizer=1e-4).fit(ref,'resid_s','terminated',strata=['patient_id'],cluster_col='cluster_copy',robust=True)
    assert actual.loc['density_10','ci_lo']==pytest.approx(model.summary.loc['density_10','exp(coef) lower 95%'])
    assert actual.loc['density_10','ci_hi']==pytest.approx(model.summary.loc['density_10','exp(coef) upper 95%'])


def test_tie_aware_fast_weighted_auc_matches_pairwise():
    from af_audit.metrics import weighted_auroc
    y=np.array([0.,1.,1.,0.,np.nan]);p=np.array([.2,.2,.9,.7,.1]);w=np.array([2.,3.,1.,4.,0.]);num=den=0.
    for i in [1,2]:
        for j in [0,3]:
            weight=w[i]*w[j];den+=weight;num+=weight*(float(p[i]>p[j])+.5*float(p[i]==p[j]))
    assert weighted_auroc(y,p,w)==pytest.approx(num/den)


def test_sustained_nontermination_history_waits_for_confirmation_buffer():
    import pandas as pd
    from af_audit.metrics import build_causal_prior_termination_history
    prior=pd.DataFrame([{'onset_s':0.,'elapsed_s':10000.,'terminated':1,'confirm_complete_s':10030.}])
    # A prediction at 3610 seconds cannot yet exclude a qualifying nonAF onset at 3600.
    before=build_causal_prior_termination_history(prior,idx_onset_s=3250.,landmark_s=360.,horizon_cutoff_s=3600.,confirmation_sec=30.)
    after=build_causal_prior_termination_history(prior,idx_onset_s=3280.,landmark_s=360.,horizon_cutoff_s=3600.,confirmation_sec=30.)
    assert before['n_prior_nonterm']==0 and after['n_prior_nonterm']==1


def test_patient_bootstrap_keeps_patients_with_only_censored_outcomes():
    import pandas as pd
    from run_real_data_audit import _patient_bootstrap_draws
    d=pd.DataFrame({'cohort':['A','A','A','B','B'],'patient_id':['p','p','q','r','s'],'resid_s':[10.,80.,5.,10.,80.],'terminated':[1,0,0,1,0]})
    draws=_patient_bootstrap_draws(d,60.,80)
    # Patient q (row 2) is censored before horizon, but must remain in the sampling frame.
    assert any(2 in ix for ix,_,_ in draws)
    assert all(set(d.cohort.to_numpy()[ix])=={'A','B'} for ix,_,_ in draws)


def test_equal_cohort_bootstrap_contrast_zero_for_identical_predictions():
    import pandas as pd
    from run_real_data_audit import _patient_cluster_bootstrap_delta
    rows=[]
    for c in ['A','B']:
        for i in range(20):rows.append(dict(cohort=c,patient_id=f'{c}{i}',resid_s=20. if i%2 else 100.,terminated=int(i%2),a=.8 if i%2 else .2,b=.8 if i%2 else .2))
    d=pd.DataFrame(rows);r=_patient_cluster_bootstrap_delta(d,'a','b','y','w',60.,n_boot=50,macro=True)
    assert r['bootstrap_valid']>=20
    assert r['delta_auroc_ci_lo']==pytest.approx(0) and r['delta_auroc_ci_hi']==pytest.approx(0)
    assert r['delta_brier_ci_lo']==pytest.approx(0) and r['delta_brier_ci_hi']==pytest.approx(0)


def test_absolute_auc_and_brier_bootstrap_intervals():
    import pandas as pd
    from run_real_data_audit import _patient_bootstrap_draws,_patient_bootstrap_metric
    d=pd.DataFrame([dict(cohort=c,patient_id=f'{c}{i}',resid_s=20. if i%2 else 100.,terminated=int(i%2),p=1. if i%2 else 0.) for c in ['A','B'] for i in range(20)])
    draws=_patient_bootstrap_draws(d,60.,50);r=_patient_bootstrap_metric(d,'p',draws,macro=True)
    assert r['bootstrap_valid']>=20 and r['auroc_ci_lo']==pytest.approx(1.) and r['brier_ci_hi']==pytest.approx(0.)
