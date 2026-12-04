"""Check continuous density against an independent midpoint quadrature."""
import csv
from pathlib import Path

import numpy as np

from run_all import charitos_density
from density_fast import exact_density

fixtures = {
    "single": ([(10,20)],100),
    "translated": ([(40,50)],100),
    "scaled": ([(20,40)],200),
    "clustered": ([(10,20),(21,31)],100),
    "dispersed": ([(10,20),(80,90)],100),
    "near_continuous": ([(0,49),(50,100)],100),
    "irregular": ([(0,4),(13,17),(19,24),(31,54)],60),
}
rows=[]
for label,(runs,window) in fixtures.items():
    spans=np.array(runs)
    af=(spans[:,1]-spans[:,0]).sum()
    fractions=(np.arange(100000)+.5)/100000
    f=np.full(fractions.shape, np.inf)
    for start in spans[:,0]:
        rest=spans[spans[:,0]>=start]
        ends=np.cumsum(rest[:,1]-rest[:,0])
        idx=np.searchsorted(ends,af*fractions)
        valid=idx<len(rest)
        j=idx[valid]
        seconds=rest[j,0]-start+af*fractions[valid]-np.r_[0,ends][j]
        f[valid]=np.minimum(f[valid],seconds/window)
    for end in spans[:,1]:
        rest=spans[spans[:,1]<=end][::-1]
        ends=np.cumsum(rest[:,1]-rest[:,0])
        idx=np.searchsorted(ends,af*fractions)
        valid=idx<len(rest)
        j=idx[valid]
        seconds=end-rest[j,1]+af*fractions[valid]-np.r_[0,ends][j]
        f[valid]=np.minimum(f[valid],seconds/window)
    reference=2*np.mean(abs(f-fractions))/(1-af/window)
    exact=exact_density(runs,window)
    assert abs(exact-charitos_density(runs,window))<1e-10
    assert abs(reference-exact)<2e-4
    rows.append((label,exact,reference,abs(reference-exact)))
with (Path(__file__).resolve().parent/"quality_control/density_reference_validation.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(("fixture","interval_density","midpoint_quadrature","absolute_error"))
    w.writerows(rows)

rng=np.random.default_rng(13)
for n in range(1,40):
    for _ in range(10):
        edges=np.sort(rng.random(2*n)*100)
        pairs=list(zip(edges[::2],edges[1::2]))
        assert abs(exact_density(pairs,100)-charitos_density(pairs,100))<1e-10

from run_all import metrics

def describe(runs, window=100, unknown=()):
    return metrics(runs, unknown, 0, window)

assert describe([])["status"]=="zero_af_burden"
assert describe([(0,100)])["status"]=="continuous_af"
assert describe([(10,20)],unknown=[(30,31)])["status"]=="insufficient_known_rhythm"
short=describe([(10,20)])
long=describe([(10,85)])
split=describe([(10,15),(15.001,20.001)])
assert np.isclose(short["density"],1) and np.isclose(long["density"],1)
assert short["runs"]!=split["runs"]
assert np.isclose(short["burden"],split["burden"]) and abs(short["density"]-split["density"])<.001
assert abs(describe([(0,49),(50,100)])["density"]-describe([(0,49),(49.5,100)])["density"])<.001
# A short gap near an otherwise high-burden window can produce a large
# density shift when the observed span surrounding it changes.
brief_left=describe([(0,49),(50,100)])["density"]
brief_center=describe([(0,49),(50,99.5)])["density"]
assert abs(brief_left-brief_center)>.1
assert abs(describe([(10,20),(80,90)])["density"]-
           describe([(10,20),(80,90)],200)["density"])>.1
