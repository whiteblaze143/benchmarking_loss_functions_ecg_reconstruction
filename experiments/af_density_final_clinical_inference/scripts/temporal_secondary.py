"""Exact support checks for denominators, common intersections and paired 24h influence."""
import numpy as np
import pandas as pd
from common import *
from window_audit import prepare,match,PRIVATE,WINDOWS,REGIMES,fit_density
from fast_cox import Cox


def main():
    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');out=[];simultaneous=[];loo=[];resolution=[]
    for coverage in [1.,.95]:
        for cohort in ['Holter','ZENODO']:
            orig=raw[raw.coverage>=coverage-1e-9];orig=orig[orig.cohort!='ZENODO'] if cohort=='Holter' else orig[orig.cohort=='ZENODO']
            for window in WINDOWS:
                z=orig[orig.window_hours==window];mixed=prepare(z,'mixed')
                for regime in REGIMES[1:]:
                    other=prepare(z,regime);a,b=match(other[other.d10.notna()],mixed[mixed.d10.notna()]);
                    if len(a):
                        f1=fit_density(a,['d10','b10']);f0=fit_density(b,['d10','b10']);out.append(dict(coverage=coverage,cohort=cohort,window_hours=window,regime=regime,**counts(a),median_burden_difference=(a.w6h_burden-b.w6h_burden).median(),median_absolute_burden_difference=(a.w6h_burden-b.w6h_burden).abs().median(),max_absolute_burden_difference=(a.w6h_burden-b.w6h_burden).abs().max(),median_density_difference=(a.w6h_density-b.w6h_density).median(),median_absolute_density_difference=(a.w6h_density-b.w6h_density).abs().median(),mixed_hr=f0.get('hr'),alternative_hr=f1.get('hr'),status=f1['status']))
            for windows in [(1,3,6,12),(6,12,24),(6,24,48)]:
                d=prepare(orig[orig.window_hours.isin(windows)],'mixed');d=d[d.d10.notna()];ids=d.groupby('episode_id').window_hours.nunique();common=sorted(ids[ids==len(windows)].index);frames={w:d[d.window_hours==w].set_index('episode_id').loc[common].reset_index() for w in windows};ref=frames[6];
                if not supported(ref):
                    for w in windows:
                        if w!=6:simultaneous.append(dict(coverage=coverage,cohort=cohort,intersection=','.join(map(str,windows)),window_hours=w,status='unsupported',**counts(ref)))
                    continue
                code=pd.factorize(ref.cohort)[0];t=ref.remaining_sec.to_numpy();e=ref.terminated.to_numpy(bool);groups=patient_groups(ref);mat={w:x[['d10','b10']].to_numpy() for w,x in frames.items()};alternatives=[w for w in windows if w!=6]
                def contrasts(idx):
                    f={w:Cox(x[idx],t[idx],e[idx],code[idx]).beta[0] for w,x in mat.items()};return np.array([f[w]-f[6] for w in alternatives])
                try:
                    point=contrasts(np.arange(len(ref)));boot=[]
                    for rep in range(1000):
                        idx,_=bootstrap_sample(groups,rep)
                        try:boot.append(contrasts(idx))
                        except (ValueError,np.linalg.LinAlgError):continue
                    arr=np.asarray(boot);sd=arr.std(axis=0,ddof=1);critical=np.quantile(np.max(np.abs((arr-point)/sd),axis=1),.95);lo=point-critical*sd;hi=point+critical*sd
                    for j,w in enumerate(alternatives):simultaneous.append(dict(coverage=coverage,cohort=cohort,intersection=','.join(map(str,windows)),window_hours=w,status='fit',**counts(ref),coefficient_difference=point[j],pointwise_lo=np.quantile(arr[:,j],.025),pointwise_hi=np.quantile(arr[:,j],.975),simultaneous_lo=lo[j],simultaneous_hi=hi[j],valid=len(arr)))
                except (ValueError,np.linalg.LinAlgError) as exc:simultaneous.append(dict(coverage=coverage,cohort=cohort,intersection=','.join(map(str,windows)),status=str(exc),**counts(ref)))
    focus=prepare(raw[(raw.cohort=='ZENODO')&(raw.coverage>=.95-1e-9)&raw.window_hours.isin([6,24])],'mixed');focus=focus[focus.d10.notna()];a,b=match(focus[focus.window_hours==24],focus[focus.window_hours==6]);
    for w,x in [(6,b),(24,a)]:resolution.append(dict(window_hours=w,episodes=len(x),patients=x.patient_id.nunique(),density_q1=x.w6h_density.quantile(.25),density_median=x.w6h_density.median(),density_q3=x.w6h_density.quantile(.75),ceiling_fraction=(x.w6h_density>=1-1e-8).mean(),median_run_count=x.w6h_runs.median(),median_coverage=x.coverage.median(),min_coverage=x.coverage.min()))
    for model in ['M3','M5']:
        diffs=[]
        for pt in a.patient_id.unique():
            u=a[a.patient_id!=pt];v=b[b.patient_id!=pt]
            try:
                fa,_,_=fitted(u,MODELS[model]);fb,_,_=fitted(v,MODELS[model]);diffs.append(fa.params_.d10-fb.params_.d10)
            except Exception:continue
        loo.append(dict(model=model,valid=len(diffs),minimum=min(diffs),median=np.median(diffs),maximum=max(diffs)))
    pd.DataFrame(out).to_csv(OUT/'window_denominator_matched_sensitivity.csv',index=False);pd.DataFrame(simultaneous).to_csv(OUT/'window_simultaneous_intervals.csv',index=False);pd.DataFrame(loo).to_csv(OUT/'vilnius_24h_loo_paired_difference.csv',index=False);pd.DataFrame(resolution).to_csv(OUT/'vilnius_24h_measurement_resolution.csv',index=False)
    print('Temporal complementary checks complete',flush=True)

if __name__=='__main__':main()
