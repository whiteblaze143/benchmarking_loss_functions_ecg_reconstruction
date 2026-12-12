"""Exact first two moments for short-lag edges on one uninterrupted beat block."""
import math


def moments(n, k, lag):
    if not (2 <= k <= n and 1 <= lag < n):
        raise ValueError('Require 2 <= k <= n and 1 <= lag < n')
    degrees = [min(i, lag) + min(n-1-i, lag) for i in range(n)]
    edges = sum(degrees) // 2
    adjacent_edge_pairs = sum(math.comb(d, 2) for d in degrees)
    disjoint_edge_pairs = math.comb(edges, 2) - adjacent_edge_pairs
    def inclusion(r):
        if k < r: return 0.
        return math.prod((k-i)/(n-i) for i in range(r))
    p2, p3, p4 = (inclusion(i) for i in (2, 3, 4))
    mean_hits = edges * p2
    second_hits = mean_hits + 2 * (adjacent_edge_pairs*p3 + disjoint_edge_pairs*p4)
    denom = math.comb(k, 2)
    return mean_hits/denom, max(0., second_hits-mean_hits**2)/denom**2
