"""Synthetic boundary and inference verification; all cohort checks are aggregate."""
import sys
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import *
from timelines import extension, history, history_values, runs_for_record, exact_density
from fast_cox import Cox
from duration import km_rmst
from window_audit import match, density_of
from segmentation import merge_known
from analyze import standardize, metrics


def fixture(spans):
    return pd.DataFrame([dict(cohort='synthetic',patient='p',record='r',start_sec=s,end_sec=e,dur_sec=e-s,rhythm=r) for s,e,r in spans])


def extract(spans):return extension.extract_episodes_from_intervals(fixture(spans),lookback_sec=21600,landmark_sec=360,horizon_sec=3600)


def test_locked_counts():
    h=reference('holter',False);z=reference('zenodo',False)
    assert (len(h),h.patient_id.nunique(),h.d10.notna().sum(),h[h.d10.notna()].patient_id.nunique())==(618,201,452,106)
    assert (len(z),z.patient_id.nunique(),z.d10.notna().sum(),z[z.d10.notna()].patient_id.nunique())==(116,16,101,11)
    assert len(h[h.b10==0])==166 and h[h.b10==0].patient_id.nunique()==128
    flow=pd.read_csv(OUT/'cohort_flow.csv');holter=flow[flow.cohort!='ZENODO'];assert holter.recordings.sum()==349 and holter.monitored_patients.sum()==329
    assert abs(holter.monitoring_hours.sum()-10981.8)<.1
    p=pd.read_csv(OUT/'cohort_reconstruction_parity.csv');assert (p[['only_rebuilt','only_locked','outcome_mismatches','max_burden_difference','max_density_difference','max_duration_difference']]==0).all().all()


@pytest.mark.parametrize('duration,expected',[(359,0),(360,0),(361,1)])
def test_six_minute_eligibility(duration,expected):
    d=extract([(0,21600,'nonAF'),(21600,21600+duration,'AF'),(21600+duration,26000,'nonAF')]);assert len(d)==expected


@pytest.mark.parametrize('duration,at60,at66',[(3600,True,True),(3601,False,True),(3960,False,True),(3961,False,False)])
def test_endpoints(duration,at60,at66):
    d=extract([(0,21600,'nonAF'),(21600,21600+duration,'AF'),(21600+duration,30000,'nonAF')]);assert bool((d.remaining_sec<=3240).iloc[0])==at60;assert bool(d.event_60m.iloc[0])==at66


def test_unknown_and_recording_censor():
    for tail in [[],[(22300,23000,'unknown')]]:
        d=extract([(0,21600,'nonAF'),(21600,22300,'AF'),*tail]);assert len(d)==1 and not d.terminated.iloc[0] and d.censored_before_60m.iloc[0]
    d=extract([(0,21500,'nonAF'),(21500,21550,'unknown'),(21550,21600,'nonAF'),(21600,22300,'AF')]);assert len(d)==0


def test_history_boundary_short_runs_and_index_exclusion():
    spans=[(0,30,'nonAF'),(30,90,'AF'),(90,21700,'nonAF'),(21700,21730,'AF'),(21730,21750,'nonAF'),(21750,22400,'AF'),(22400,23000,'nonAF')]
    d=extract(spans);assert len(d)==1;assert d.w6h_runs.iloc[0]==1 and d.w6h_burden.iloc[0]==pytest.approx(30/21600);assert d.w6h_density.iloc[0]==pytest.approx(1.)
    spans=[(0,120,'AF'),(120,21630,'nonAF'),(21630,22000,'AF'),(22000,23000,'nonAF')]
    d=extract(spans);assert d.w6h_burden.iloc[0]==pytest.approx(90/21600);assert d.exact_last_af_dur_sec.iloc[0]==120


def test_undefined_zero_and_continuous():
    assert np.isnan(history_values([(0,100,'nonAF')],100)[2]);assert np.isnan(history_values([(0,100,'AF')],100)[2]);assert np.isnan(density_of([],100)[1]);assert np.isnan(density_of([(0,100)],100)[1])


def test_density_invariance_and_exact_example():
    for start in [0,10,70]:assert exact_density([(start,start+10)],100)==pytest.approx(1.)
    s=[(3,7),(30,42),(80,90)];reverse=[(100-e,100-a) for a,e in s[::-1]];assert exact_density(s,100)==pytest.approx(exact_density(reverse,100))
    assert exact_density([(0,10),(90,100)],100)==pytest.approx(.5)


def test_bootstrap_groups_duplicate_ids_and_pair():
    d=reference('holter');groups=patient_groups(d);idx,clusters=bootstrap_sample(groups,1);assert len(np.unique(clusters))==106;assert len(np.unique(idx))<len(idx)
    z=d.iloc[idx].assign(cluster=clusters);assert z.groupby('cluster').patient_id.nunique().max()==1
    assert np.array_equal(idx,bootstrap_sample(groups,1)[0]);assert np.array_equal(clusters,bootstrap_sample(groups,1)[1])


def test_fast_cox_full_and_capped_matches_reference():
    d=reference('holter');code=pd.factorize(d.cohort)[0]
    for model,cap in [('M3',None),('M5',3600)]:
        cols=['d10']+[v for v in MODELS[model] if v!='d10' and d[v].std()>1e-9];x=d[cols].to_numpy();c=Cox(x,d.remaining_sec.to_numpy(),d.terminated.to_numpy(bool),code,cap);old,_,_=fitted(d,cols,cap)
        assert np.allclose(c.beta,old.params_.loc[cols],atol=2e-4)
        p=c.standardized(x,code,[3600],[5.,9.])[0];q=standardize(old,d,[5.,9.],'d10',3600);assert np.allclose(p,q,atol=1e-4)
        x2=x.copy();x2[:,0]=5.;assert np.isclose(1-c.survival(x2,code,[3600]).mean(),p[0])
        assert np.isclose((p[1]-p[0]),q[1]-q[0],atol=1e-4);assert np.isclose(np.exp(c.beta[0]),np.exp(old.params_.d10),atol=1e-4)


def test_ipcw_orientation_and_censoring():
    t=np.array([100.,200.,5000.,5000.]);e=np.array([1,0,0,0]);_,y,w=metrics.corrected_ipcw_B_numpy(t,e,3600);assert y[0]==1 and w[1]==0 and y[2]==y[3]==0
    auc,b,_=metrics.fast_weighted_auroc_and_briers(y,w,np.array([.99,.5,.01,.01]));assert auc==pytest.approx(1.) and b<.01


def test_rmst():
    assert km_rmst(np.array([1800.,1800.]),np.array([True,True]),3600)==pytest.approx(30.)
    assert km_rmst(np.array([1800.,3600.]),np.array([True,True]),3600)==pytest.approx(45.)


def test_history_gap_never_bridges_unknown():
    g=[(0,10,'AF'),(10,15,'unknown'),(15,25,'AF')];assert merge_known(g,0,300)==g
    g=[(0,10,'AF'),(10,15,'nonAF'),(15,25,'AF')];assert merge_known(g,0,5)==[(0,25,'AF')]
    known,af,density,_=history_values([(0,10,'AF'),(10,20,'unknown'),(20,100,'nonAF')],100);assert known==90 and af==10 and density==pytest.approx(1.)


def test_causal_prior_truncation():
    spans=[(0,21600,'nonAF'),(21600,22000,'AF'),(22000,22500,'nonAF'),(22500,23000,'AF'),(23000,24000,'nonAF'),(24000,24500,'AF'),(24500,26000,'nonAF')]
    full=extract(spans);truncated=extract(spans[:-2]);cols=['f4_n_prior_resolved_60m','f4_n_prior_term_60m','f5_running_mean_w6h_density'];pd.testing.assert_frame_equal(full.iloc[:2][cols].reset_index(drop=True),truncated[cols].reset_index(drop=True))


@pytest.mark.parametrize('truth',[(0.,0.),(0.,.7),(.7,0.)])
def test_simulated_associations(truth):
    rng=np.random.default_rng(294);x=rng.normal(size=(4000,2));t=rng.exponential(1/np.exp(x@np.asarray(truth)));c=rng.exponential(3,size=len(t));e=t<c;fit=Cox(x,np.minimum(t,c),e,np.zeros(len(t),int));assert np.max(np.abs(fit.beta-truth))<.09


def test_between_within_and_influence():
    rng=np.random.default_rng(123);n=500;patient=np.repeat(np.arange(n),8);between=np.repeat(rng.normal(size=n),8);within=rng.normal(size=len(patient));within-=pd.Series(within).groupby(patient).transform('mean').to_numpy();x=np.column_stack([between,within]);
    for truth in [np.array([-.6,0.]),np.array([-.6,.6])]:
        t=rng.exponential(1/np.exp(x@truth));c=rng.exponential(4,size=len(t));fit=Cox(x,np.minimum(t,c),t<c,np.zeros(len(t),int));assert np.max(np.abs(fit.beta-truth))<.08
    x0=rng.normal(size=(1500,2));t=rng.exponential(size=len(x0));e=np.ones(len(t),bool);x1=np.column_stack([np.full(1000,2.),rng.normal(size=1000)]);t1=rng.exponential(5,size=1000);big=Cox(np.vstack([x0,x1]),np.r_[t,t1],np.r_[e,np.ones(1000,bool)],np.zeros(2500,int));small=Cox(x0,t,e,np.zeros(len(t),int));assert big.beta[0]<-.3 and abs(small.beta[0])<.12


def test_weibull_negative_duration_dependence():
    from scipy.stats import weibull_min
    rng=np.random.default_rng(313);t=rng.weibull(.55,5000);shape,_,_=weibull_min.fit(t,floc=0);assert abs(shape-.55)<.04


def test_matched_disjoint_and_privacy():
    d=reference('holter');assert all(set(d[d.cohort==c].patient_id).isdisjoint(d[d.cohort!=c].patient_id) for c in d.cohort.unique())
    forbidden={'patient_id','recording_id','episode_id','raw_patient','record','patient'}
    for p in OUT.glob('*.csv'):assert not forbidden.intersection(pd.read_csv(p,nrows=0).columns),p
    assert not list(BASE.glob('**/*.parquet'))
    subprocess.run(['git','diff','--exit-code','bfa51e5a','--','experiments/af_density_clinical_revision','experiments/entrench_af','experiments/af_termination_four_cohort_audit_v2'],cwd=ROOT,check=True,capture_output=True)


def test_reference_prediction_feature_availability():
    from prediction_final import ARMS
    d=reference('holter',False)
    assert (d.w6h_density.isna()==d.w6h_burden.eq(0)).all()
    assert all('episode_id' not in features and 'remaining_sec' not in features and 'terminated' not in features and 'f5_running_mean_w6h_density' not in features for features in ARMS.values())
    assert 'w6h_zero' in ARMS['P2']


def test_temporal_matching_and_all_coverage_grid():
    from timelines import PRIVATE
    from window_audit import prepare
    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');d=prepare(raw[(raw.coverage>=.95-1e-9)&(raw.cohort=='ZENODO')],'mixed');d=d[d.d10.notna()]
    a,b=match(d[d.window_hours==24],d[d.window_hours==6]);assert len(a)==138 and a.patient_id.nunique()==13
    assert np.array_equal(a.episode_id,b.episode_id) and np.array_equal(a.patient_id,b.patient_id)
    f=pd.read_csv(OUT/'window_feasibility.csv');assert len(f)==13500 and set(f.coverage)=={1,.99,.975,.95,.9} and f.window_hours.nunique()==15
    assert f.gap_cap_sec.nunique()==6 and f.regime.nunique()==5
    assert len(pd.read_csv(OUT/'window_missingness_sensitivity.csv'))==13500


def test_paired_probabilities_export_and_scaling():
    d=pd.read_csv(OUT/'holter_standardized_probabilities.csv');s=pd.read_csv(OUT/'holter_paired_probability_contrasts.csv')
    q=d[(d.model=='M3')&(d.fit_cap_sec=='full')&(d.horizon_sec==3600)&(d.target=='original')].set_index('density')
    c=s[(s.model=='M3')&(s.fit_cap_sec=='full')&(s.horizon_sec==3600)&(s.target=='original')&(s.contrast=='0.50_to_0.90')&(s.support_scope=='all')].set_index('metric')
    assert c.loc['difference','estimate']==pytest.approx(q.loc[.9,'estimate']-q.loc[.5,'estimate']);assert c.loc['ratio','estimate']==pytest.approx(q.loc[.9,'estimate']/q.loc[.5,'estimate']);assert (c.valid==5000).all()
    assert c.loc['difference','lo']<0<c.loc['difference','hi']
    d=reference('holter');x=d[['d10','b10']].to_numpy();strata=pd.factorize(d.cohort)[0];t=d.remaining_sec.to_numpy();e=d.terminated.to_numpy(bool)
    first=Cox(x,t,e,strata);raw=x/10;second=Cox(raw,t,e,strata);assert np.allclose(first.beta,second.beta/10,atol=1e-6)


def test_calibration_orientation():
    rng=np.random.default_rng(915);p=rng.uniform(.05,.95,10000);y=rng.binomial(1,p);w=np.ones(len(p));cal=metrics.eval_cal(y,w,p);assert .85<cal['cal_slope']<1.15 and abs(cal['cal_logit_int'])<.1


def test_frailty_model_recovers_negative_duration_dependence():
    from heterogeneity_final import frailty
    rng=np.random.default_rng(343);n=2200;shape=.6;d=rng.normal(size=n);b=rng.normal(size=n);base=.1**shape;t=(base+rng.exponential(1/np.exp(.3*d)))**(1/shape);c=.1+rng.exponential(8,size=n);event=t<c;rem=(np.minimum(t,c)-.1)*3600
    frame=pd.DataFrame(dict(cohort='synthetic',patient_id=np.arange(n),remaining_sec=rem,terminated=event,d10=d,b10=b));opt,p=frailty(frame);assert opt.success and abs(p[0]-shape)<.12 and abs(np.log(p[2])-.3)<.12


def test_no_missing_index_history_and_horizon_censor():
    d=reference('holter',False);assert (d.historical_coverage>=1-1e-9).all();assert np.allclose(d.landmark_sec-d.onset_sec,360,rtol=0,atol=1e-9);assert (d.remaining_sec>0).all()
    for h,events,cens in [(3240,341,11),(3600,347,12)]:
        vals=counts(d,h);assert (vals['events'],vals['censored'])==(events,cens)


def test_density_lower_bound_from_longest_run():
    rng=np.random.default_rng(73)
    for _ in range(30):
        durations=rng.uniform(1,10,8);gaps=rng.uniform(1,12,8);starts=np.r_[0,np.cumsum((durations+gaps)[:-1])];spans=list(zip(starts,starts+durations));length=float((durations+gaps).sum());density=exact_density(spans,length);share=durations.max()/durations.sum();assert density>=share**2-1e-10
    d=reference('holter');assert (d.w6h_density+1e-8>=d.w6h_longest_share_fill**2).all()


def test_heatmap_and_figure_privacy_counts():
    d=pd.read_csv(OUT/'duration_heatmap.csv');assert (d.patients<=d.episodes).all();total=d.groupby(['population','cohort']).episodes.sum().to_dict()
    assert total[('holter','all')]==452 and total[('zenodo','all')]==101
    assert total[('holter','IRIDIA')]==80 and total[('holter','LTAFDB')]==254 and total[('holter','SHDB')]==118
    from PIL import Image
    for p in (BASE/'figures').glob('*_300dpi.png'):
        with Image.open(p) as im:assert im.mode=='RGB' and abs(im.info['dpi'][0]-300)<1
        assert (BASE/'figures'/(p.name.replace('_300dpi.png','.pdf'))).exists()
        assert (BASE/'figures'/(p.name.replace('_300dpi.png','.svg'))).exists()


def test_hrs_character_counts_and_sections():
    count=pd.read_csv(OUT/'hrs_character_counts.csv');assert len(count)==6
    for r in count.itertuples():
        text=(BASE/'reports'/f'HRS_{r.candidate}_{r.version}.txt').read_text().rstrip('\n');title,body=text.split('\n\n',1)
        assert len(title)==r.title_characters and len(body)==r.body_and_caption_characters<=r.limit
        for heading in ['Background:','Objective:','Methods:','Results:','Conclusion:']:assert heading in body
