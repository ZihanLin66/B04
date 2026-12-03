"""Exact platform-score/cardinality/timing assignment without enumerating maps."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_large_members(left,right,events,period,anchor_tol,allow_timing):
    n,m=len(left),len(right)
    if not n or not m:return []
    scale=min(n,m)+1
    weight=np.full((n,m+n),-1000000.,dtype=float);weight[:,m:]=0
    error=np.zeros_like(weight)
    for a,i in enumerate(left):
        for b,j in enumerate(right):
            common=(set(events[i]['platforms'].split('|'))-{''})&(set(events[j]['platforms'].split('|'))-{''})
            if common:weight[a,b]=len(common)*scale+1
            error[a,b]=abs(events[j]['start_s']-events[i]['start_s']-period)*1e6
    def solve(timed=False,forbidden=None):
        w=weight.copy()
        if timed:w[:,:m][error[:,:m]>anchor_tol]=-1000000
        if forbidden is not None:w[forbidden]=-1000000
        cost=-w
        if timed:cost=cost*((n+1)*(anchor_tol+1)+1)+error
        rows,cols=linear_sum_assignment(cost)
        pairs=[(int(a),int(b)) for a,b in zip(rows,cols) if b<m and w[a,b]>0]
        score=sum(weight[a,b] for a,b in pairs)
        total_error=sum(error[a,b] for a,b in pairs)
        return pairs,score,total_error
    pairs,best,_=solve()
    if not any(solve(forbidden=pair)[1]==best for pair in pairs):
        return [(left[a],right[b]) for a,b in pairs]
    if not allow_timing:return None
    pairs,score,total_error=solve(timed=True)
    if score!=best or not pairs:return None
    for pair in pairs:
        _,alternative,alt_error=solve(timed=True,forbidden=pair)
        if alternative==best and round(alt_error,3)==round(total_error,3):return None
    return [(left[a],right[b]) for a,b in pairs]
