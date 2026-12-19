"""Independent history reconstruction and matched temporal-scale contrasts."""
from collections import Counter
import hashlib
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from common import *
from timelines import read_timelines, coalesce, PRIVATE, exact_density, extension
from fast_cox import Cox

WINDOWS=[.5,1,2,3,4,6,8,12,18,24,36,48,72,96,120]
COVERAGE=[1.,.99,.975,.95,.9]
GAPS=[30,60,120,300,600,np.inf]
REGIMES=['mixed','unknown_nonAF','unknown_AF','bridge','known_concat']


def density_of(af, length):
    af=extension.merge_intervals(af)
    amount=sum(e-s for s,e in af)
    value=exact_density(af,length) if amount>1e-9 and amount<length-1e-9 else np.nan
    return amount/length if length>0 else np.nan,value,len(af),max((e-s for s,e in af),default=0)/amount if amount>0 else np.nan, length-af[-1][1] if af else np.nan


def reconstruct_record(task):
    (cohort,patient,record),g=task
    intervals=coalesce(g); a=np.asarray([x[0] for x in intervals]);b=np.asarray([x[1] for x in intervals]);rh=np.asarray([x[2] for x in intervals]);rows=[]
    prior_dur=np.nan;ordinal=0
    for i in np.flatnonzero(rh=='AF'):
        ordinal+=1;t0=a[i];duration=b[i]-a[i];last=prior_dur;prior_dur=duration
        if i==0 or rh[i-1]!='nonAF' or duration<=360:continue
        terminated=i+1<len(rh) and rh[i+1]=='nonAF';rec_start=a[0];rec_end=b[-1]
        for w in WINDOWS:
            length=w*3600;start=t0-length
            if start<rec_start-1e-6:continue
            left=np.searchsorted(b,start,side='right');right=i
            ss=np.maximum(a[left:right],start)-start;ee=np.minimum(b[left:right],t0)-start;labels=rh[left:right];dur=ee-ss
            known=float(dur[labels!='unknown'].sum());coverage=known/length
            if coverage<.9-1e-9:continue
            gap=max(dur[labels=='unknown'],default=0.)
            af=[(float(s),float(e)) for s,e,r in zip(ss,ee,labels) if r=='AF'];unknown=[(float(s),float(e)) for s,e,r in zip(ss,ee,labels) if r=='unknown']
            primary=density_of(af,length)
            if not unknown:
                upper=bridge=concat=primary
            else:
                upper=density_of(af+unknown,length)
                bridges=[(float(ss[j]),float(ee[j])) for j in range(1,len(labels)-1) if labels[j]=='unknown' and labels[j-1]==labels[j+1]=='AF']
                bridge=density_of(af+bridges,length)
                concat_intervals=[];cursor=0.
                for span,r in zip(dur,labels):
                    if r=='unknown':continue
                    if r=='AF':concat_intervals.append((cursor,cursor+span))
                    cursor+=span
                concat=density_of(concat_intervals,known)
            row=dict(cohort=cohort,patient_id=f'{cohort}:{patient}',recording_id=f'{cohort}:{record}',episode_id=f'{cohort}:{record}:r{ordinal:04d}',onset_sec=t0,offset_sec=b[i],remaining_sec=duration-360,terminated=terminated,recording_start=rec_start,recording_end=rec_end,window_hours=w,coverage=coverage,max_unknown_gap=gap,log_exact_last_dur=np.log1p(last) if np.isfinite(last) else 0.,has_prior_af=float(np.isfinite(last)))
            for regime,result in [('unknown_nonAF',primary),('unknown_AF',upper),('bridge',bridge),('known_concat',concat),('mixed',(primary[0]*length/known,*primary[1:]))]:
                for k,v in zip(['burden','density','runs','share','recency'],result):row[regime+'_'+k]=v
            rows.append(row)
    return rows


def reconstruct():
    p=PRIVATE/'final_window_features.parquet'
    if p.exists():return pd.read_parquet(p)
    timeline=read_timelines();tasks=list(timeline.groupby(['cohort','patient','record']))
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,batch in enumerate(pool.map(reconstruct_record,tasks,chunksize=2)):
            rows.extend(batch)
            if (i+1)%50==0:print('window records',i+1,'of',len(tasks),flush=True)
    d=pd.DataFrame(rows);d.to_parquet(p,index=False);return d


def prepare(raw,regime):
    d=raw.copy();d['w6h_burden']=d[regime+'_burden'];d['w6h_density']=d[regime+'_density'];d['b10']=10*d.w6h_burden;d['d10']=10*d.w6h_density
    d['w6h_runs']=d[regime+'_runs'];d['w6h_log_runs']=np.log1p(d.w6h_runs);d['w6h_longest_share_fill']=d[regime+'_share'].fillna(0);d['w6h_log_recency']=np.log1p(d[regime+'_recency'].fillna(3600*d.window_hours));d['T']=d.remaining_sec;d['E']=d.terminated.astype(int)
    return d.reset_index(drop=True)


def describe(d,total):
    n=d.patient_id.value_counts();z=d[d.d10.notna()];p=z.patient_id.value_counts()
    return {**counts(d),'enrolled':total,'retained_fraction':len(n)/total,'defined':len(z),'defined_patients':len(p),'defined_observed_events':int(z.terminated.sum()),'known_endpoint':int((d.terminated|(d.remaining_sec>=3600)).sum()),'recurrent_patients':int((n>1).sum()),'median_burden':d.w6h_burden.median(),'median_density':z.w6h_density.median(),'density_q1':z.w6h_density.quantile(.25),'density_q3':z.w6h_density.quantile(.75),'ceiling_fraction':(z.w6h_density>=1-1e-8).mean(),'median_runs':d.w6h_runs.median(),'max_patient_episodes':n.max() if len(n) else 0,'effective_patients':len(d)**2/(n**2).sum() if len(n) else 0}


FIT_CACHE={}

def fit_density(d,cols):
    if not supported(d):return dict(status='unsupported')
    key=hashlib.sha256(pd.util.hash_pandas_object(d[['T','E','cohort','patient_id',*cols]],index=False).to_numpy().tobytes()).digest()
    if key in FIT_CACHE:return FIT_CACHE[key]
    try:
        fit,_,_=fitted(d,cols);s=fit.summary.loc['d10'];result=dict(status='fit',hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],coefficient=fit.params_.d10,p=s['p'],warning=fit.clinical_convergence_warning)
    except Exception as exc:result=dict(status=type(exc).__name__)
    FIT_CACHE[key]=result
    return result


def match(alt,ref):
    ids=sorted(set(alt.episode_id)&set(ref.episode_id));a=alt.set_index('episode_id').loc[ids].reset_index();b=ref.set_index('episode_id').loc[ids].reset_index()
    assert np.allclose(a.remaining_sec,b.remaining_sec) and np.array_equal(a.terminated,b.terminated)
    return a,b


def cohort_parts(d):
    return [('Holter',d[d.cohort!='ZENODO']),('pooled',d),*((c,d[d.cohort==c]) for c in ['IRIDIA','LTAFDB','SHDB','ZENODO'])]


def window_job(task):
    coverage, window = task
    data = WINDOW_DATA
    totals={'IRIDIA':152,'LTAFDB':84,'SHDB':93,'ZENODO':39,'Holter':329,'pooled':368}
    rows=[];sensitivity=[];matched=[];direct=[]
    refraw=data[(data.window_hours==6)&(data.coverage>=coverage-1e-9)]
    raw=data[(data.window_hours==window)&(data.coverage>=coverage-1e-9)]
    for gap in GAPS:
        restricted=raw[raw.max_unknown_gap<=gap+1e-9]
        for regime in REGIMES:
            d=prepare(restricted,regime)
            for cohort,z in cohort_parts(d):
                row=dict(coverage=coverage,gap_cap_sec=gap if np.isfinite(gap) else 'unrestricted',regime=regime,window_hours=window,cohort=cohort,**describe(z,totals[cohort]));rows.append(row)
                # Coverage/assignment sensitivity on unrestricted gaps and each cap at 6/24h.
                if np.isinf(gap) or window in [6,24]:
                    defined=z[z.d10.notna()];base=dict(coverage=coverage,gap_cap_sec=row['gap_cap_sec'],regime=regime,window_hours=window,cohort=cohort,**counts(defined))
                    sensitivity.append(dict(**base,**fit_density(defined,['b10','d10'])))
    # Canonical mixed-denominator result, natural and exact episode/patient matched.
    d=prepare(raw,'mixed'); ref=prepare(refraw,'mixed')
    for cohort,z in cohort_parts(d):
        r=dict(cohort_parts(ref))[cohort];z=z[z.d10.notna()];r=r[r.d10.notna()];a,b=match(z,r)
        pts=set(z.patient_id)&set(r.patient_id)
        for pop,frame in [('natural',z),('matched_alt',a),('matched_6h',b),('patient_matched_alt',z[z.patient_id.isin(pts)]),('patient_matched_6h',r[r.patient_id.isin(pts)])]:
            for model in ['M3','M5']:
                matched.append(dict(coverage=coverage,window_hours=window,cohort=cohort,population=pop,model=model,**counts(frame),**fit_density(frame,MODELS[model])))
        if coverage in [1.,.95] and window!=6 and cohort in ['Holter','ZENODO']:
            direct.extend(paired(a,b,coverage,window,cohort))
    print('windows assessed',coverage,window,flush=True)
    return rows,sensitivity,matched,direct


def all_feasibility(data):
    global WINDOW_DATA
    WINDOW_DATA=data
    rows=[];sensitivity=[];matched=[];direct=[]
    jobs=list(product(COVERAGE,WINDOWS))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(window_job,jobs,chunksize=1):
            for dest,part in zip([rows,sensitivity,matched,direct],batch):dest.extend(part)
    pd.DataFrame(rows).to_csv(OUT/'window_feasibility.csv',index=False);pd.DataFrame(sensitivity).to_csv(OUT/'window_missingness_sensitivity.csv',index=False);pd.DataFrame(matched).to_csv(OUT/'window_matched_associations.csv',index=False)
    df=pd.DataFrame(direct);df['holm_p']=np.nan
    for _,g in df[df.p.notna()].groupby(['coverage','cohort','model','comparison']):df.loc[g.index,'holm_p']=multipletests(g.p,method='holm')[1]
    df.to_csv(OUT/'window_paired_contrasts.csv',index=False)


def paired(a,b,coverage,w,cohort,draws=1000):
    rows=[];basic=dict(coverage=coverage,window_hours=w,cohort=cohort,**counts(a))
    if not supported(a):return [dict(**basic,model=m,comparison=comp,status='unsupported',p=np.nan) for m in ['M3','M5'] for comp in ['separate','joint']]
    a=a.reset_index(drop=True);b=b.reset_index(drop=True);code=pd.factorize(a.cohort)[0];time=a.remaining_sec.to_numpy();event=a.terminated.to_numpy(bool);groups=patient_groups(a)
    for m in ['M3','M5']:
        cols=['d10']+[v for v in MODELS[m] if v!='d10' and v!='has_prior_af'];x=a[cols].to_numpy();y=b[cols].to_numpy()
        joint=np.column_stack([x,y[:,:2]])
        try:
            fa=Cox(x,time,event,code);fb=Cox(y,time,event,code);fj=Cox(joint,time,event,code)
            point=[fa.beta[0]-fb.beta[0],fj.beta[0]-fj.beta[len(cols)]]
            pa=fa.standardized(x,code,[3600],[5.,9.])[0];pb=fb.standardized(y,code,[3600],[5.,9.])[0]
            store=[];fail=0
            for rep in range(draws):
                idx,_=bootstrap_sample(groups,rep)
                try:
                    u=Cox(x[idx],time[idx],event[idx],code[idx]);v=Cox(y[idx],time[idx],event[idx],code[idx]);j=Cox(joint[idx],time[idx],event[idx],code[idx]);pu=u.standardized(x,code,[3600],[5.,9.])[0];pv=v.standardized(y,code,[3600],[5.,9.])[0]
                    store.append([u.beta[0]-v.beta[0],j.beta[0]-j.beta[len(cols)],(pu[1]-pu[0])-(pv[1]-pv[0])])
                except (ValueError,np.linalg.LinAlgError):fail+=1
            if not store:raise ValueError('no bootstrap fits')
            bs=np.asarray(store)
            for i,label in enumerate(['separate','joint']):
                sd=bs[:,i].std(ddof=1);p=2*norm.sf(abs(point[i])/sd) if sd>0 else np.nan
                rows.append(dict(**basic,model=m,comparison=label,status='fit',alt_hr=np.exp(fa.beta[0] if i==0 else fj.beta[0]),ref_hr=np.exp(fb.beta[0] if i==0 else fj.beta[len(cols)]),coefficient_difference=point[i],lo=np.quantile(bs[:,i],.025),hi=np.quantile(bs[:,i],.975),p=p,valid=len(bs),failed=fail,probability_difference_24minus6=(pa[1]-pa[0])-(pb[1]-pb[0]),probability_lo=np.quantile(bs[:,2],.025),probability_hi=np.quantile(bs[:,2],.975)))
        except (ValueError,np.linalg.LinAlgError) as exc:rows.append(dict(**basic,model=m,comparison='separate_and_joint',status=str(exc),p=np.nan))
    return rows


def intersections(data):
    rows=[]
    for coverage in [1.,.95]:
        for windows in [(1,3,6,12),(6,12,24),(6,24,48)]:
            subset=prepare(data[(data.coverage>=coverage-1e-9)&data.window_hours.isin(windows)],'mixed');subset=subset[subset.d10.notna()]
            ids=subset.groupby('episode_id').window_hours.nunique();subset=subset[subset.episode_id.isin(ids[ids==len(windows)].index)]
            for w,g in subset.groupby('window_hours'):
                for cohort,z in cohort_parts(g):
                    for model in ['M3','M5']:rows.append(dict(coverage=coverage,intersection=','.join(map(str,windows)),window_hours=w,cohort=cohort,model=model,**counts(z),**fit_density(z,MODELS[model])))
    pd.DataFrame(rows).to_csv(OUT/'window_common_intersections.csv',index=False)


if __name__=='__main__':
    raw=reconstruct();intersections(raw);all_feasibility(raw)
