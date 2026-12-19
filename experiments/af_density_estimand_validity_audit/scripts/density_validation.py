"""Independent minimum-contiguous-interval numerical integration."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import quad
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_termination'))
from density_fast import exact_density


def independent_density(spans,window):
    spans=np.asarray(spans,dtype=float)
    if len(spans)==0:return np.nan
    duration=spans[:,1]-spans[:,0];prefix=np.r_[0.,np.cumsum(duration)];af=prefix[-1]
    if not 0<af<window:return np.nan
    def inverse(amount,side):
        j=np.searchsorted(prefix,amount,side=side)-1;j=int(np.clip(j,0,len(duration)-1));return spans[j,0]+amount-prefix[j]
    def f(x):
        if x<=0:return 0.
        candidates=np.unique(np.clip(np.r_[0.,af-x,prefix,prefix-x],0,af-x))
        shortest=min(inverse(u+x,'left')-inverse(u,'right') for u in candidates)
        return abs(shortest/window-x/af)
    cuts=np.unique(np.r_[0.,af,[abs(a-b) for a in prefix for b in prefix]])
    val=sum(quad(f,a,b,epsabs=1e-10,limit=200)[0] for a,b in zip(cuts[:-1],cuts[1:]) if b>a)
    return 2*val/(af*(1-af/window))


def main():
    rng=np.random.default_rng(20261219);cases=[('single',[(20,30)],100),('two_equal_spaced',[(0,10),(90,100)],100),('translation',[(10,20),(60,70)],100),('reversed',[(30,40),(80,90)],100),('near_continuous',[(0,99.999999)],100),('short_run',[(10,10.00001),(70,70.00001)],100)]
    for k in range(100):
        n=int(rng.integers(1,8));dur=rng.uniform(.1,10,n);gaps=rng.uniform(.1,10,n+1);starts=gaps[0]+np.r_[0,np.cumsum(dur[:-1]+gaps[1:-1])];spans=list(zip(starts,starts+dur));cases.append((f'random_{k}',spans,float(np.sum(dur)+np.sum(gaps))))
    rows=[]
    for name,spans,w in cases:
        try:
            independent=independent_density(spans,w);production=exact_density(spans,w);rows.append(dict(case=name,runs=len(spans),window=w,burden=sum(b-a for a,b in spans)/w,independent=independent,production=production,abs_error=abs(independent-production)))
        except Exception as exc:rows.append(dict(case=name,status=type(exc).__name__))
    out=pd.DataFrame(rows);out.to_csv(BASE/'results/density_validation.csv',index=False);print('cases',len(out),'maximum discrepancy',out.abs_error.max(),flush=True)
    assert out.abs_error.max()<1e-6

if __name__=='__main__':main()
