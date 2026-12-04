"""Vectorized evaluation of the continuous lower-envelope integral."""
import numpy as np


def exact_density(clips, duration):
    spans = np.asarray(clips)
    prefix = np.r_[0., np.cumsum(spans[:, 1]-spans[:, 0])]
    af = prefix[-1]
    i, j = np.triu_indices(len(spans))
    amount = prefix[j+1]-prefix[i]
    gaps = spans[j,1]-spans[i,0]-amount
    gaps[i==j] = 0
    order = np.argsort(amount)
    amount = amount[order]
    best = np.minimum.accumulate(gaps[order][::-1])[::-1]
    first = np.r_[True, amount[1:] != amount[:-1]]
    cuts = np.r_[0., amount[first]]
    low = cuts[:-1]
    high = cuts[1:]
    slope = 1/duration - 1/af
    intercepts = best[first]/duration
    root = np.clip(-intercepts/slope, low, high)
    area = .5*(np.abs(slope*low+intercepts)*(root-low)
               + np.abs(slope*high+intercepts)*(high-root)
               + np.abs(slope*root+intercepts)*(high-low))
    return 2*area.sum()/af/(1-af/duration)
