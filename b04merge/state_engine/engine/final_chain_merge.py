"""Merge consecutive same-receiver finalized chains, without state labels."""
from bisect import bisect_left,bisect_right
import heapq
import math


def propose_final_merges_indexed(chains,events,period=.4,tolerance=.1):
    """Same greedy rule and tie order, with indexed endpoints and intervals."""
    paths=[list(c) for c in chains if c]
    if not paths:return []
    sensors={e:set(events[e]['platforms'].split('|'))-{''} for c in paths for e in c}
    def start(e,pf):return float(events[e].get('platform_start_s',{}).get(pf,events[e]['start_s']))
    # Preserve the reference implementation for unusual nonchronological or
    # highly skewed input. Normal receiver offsets are much shorter than a gap.
    safe_skew=max(0.,period-tolerance)/4.
    if any(events[b]['start_s']<events[a]['start_s'] for c in paths for a,b in zip(c,c[1:])) or any(
            abs(start(e,pf)-events[e]['start_s'])>safe_skew for e in sensors for pf in sensors[e]):
        return propose_final_merges(paths,events,period,tolerance)
    heads=[c[0] for c in paths];tails=[c[-1] for c in paths]
    active=[True]*len(paths);versions=[0]*len(paths);parents=list(range(len(paths)))
    timeline={};head_index={}
    for owner,c in enumerate(paths):
        for e in c:
            for pf in sensors[e]:timeline.setdefault(pf,[]).append((start(e,pf),owner))
        for pf in sensors[c[0]]:head_index.setdefault(pf,[]).append((start(c[0],pf),owner))
    timeline={pf:sorted(rows) for pf,rows in timeline.items()}
    timeline_times={pf:[x[0] for x in rows] for pf,rows in timeline.items()}
    head_index={pf:sorted(rows) for pf,rows in head_index.items()}
    head_times={pf:[x[0] for x in rows] for pf,rows in head_index.items()}
    def owner(k):
        while parents[k]!=k:
            parents[k]=parents[parents[k]];k=parents[k]
        return k
    def consecutive(i,j,pf,lo,hi):
        rows=timeline[pf];a=bisect_right(timeline_times[pf],lo);b=bisect_left(timeline_times[pf],hi)
        return not any(owner(rows[k][1]) not in (i,j) for k in range(a,b))
    heap=[]
    def propose(i):
        a=tails[i]
        for pf in sensors[a]:
            lo=start(a,pf);times=head_times.get(pf,[]);rows=head_index.get(pf,[])
            lower=math.nextafter(lo+period-tolerance-1e-9,-math.inf) if hasattr(math,'nextafter') else lo+period-tolerance-2e-9
            upper=math.nextafter(lo+period+tolerance+1e-9,math.inf) if hasattr(math,'nextafter') else lo+period+tolerance+2e-9
            for index in range(bisect_left(times,lower),bisect_right(times,upper)):
                hi,j=rows[index]
                if not active[j] or i==j or events[heads[j]]['start_s']<=events[a]['start_s']:continue
                gap=hi-lo;residual=abs(gap-period)
                if residual>tolerance+1e-9 or not consecutive(i,j,pf,lo,hi):continue
                heapq.heappush(heap,(residual,i,j,pf,gap,versions[i]))
    for i in range(len(paths)):propose(i)
    records=[]
    while heap:
        residual,i,j,pf,gap,version=heapq.heappop(heap)
        if not active[i] or not active[j] or version!=versions[i]:continue
        if not consecutive(i,j,pf,start(tails[i],pf),start(heads[j],pf)):continue
        records.append(dict(from_event=tails[i],to_event=heads[j],platform_id=pf,
            interval_s=gap,residual_s=residual,tolerance_s=tolerance))
        parents[j]=i;active[j]=False;tails[i]=tails[j];versions[i]+=1
        propose(i)
    return records


def propose_final_merges(chains,events,period=.4,tolerance=.1):
    paths=[list(c) for c in chains if c];records=[]
    while True:
        choices=[]
        for i,a in enumerate(paths):
            for j,b in enumerate(paths):
                if i==j or events[b[0]]['start_s']<=events[a[-1]]['start_s']:continue
                shared=set(events[a[-1]]['platforms'].split('|'))&set(events[b[0]]['platforms'].split('|'))-{''}
                for pf in shared:
                    start=lambda eid:float(events[eid].get('platform_start_s',{}).get(pf,events[eid]['start_s']))
                    gap=start(b[0])-start(a[-1])
                    if abs(gap-period)>tolerance+1e-9:continue
                    # They must be consecutive chain intervals on this receiver.
                    if any(k not in (i,j) and any(pf in events[e]['platforms'].split('|') and start(a[-1])<start(e)<start(b[0]) for e in c) for k,c in enumerate(paths)):continue
                    choices.append((abs(gap-period),i,j,pf,gap))
        if not choices:break
        _,i,j,pf,gap=min(choices)
        a=paths[i];b=paths[j]
        records.append(dict(from_event=a[-1],to_event=b[0],platform_id=pf,
            interval_s=gap,residual_s=abs(gap-period),tolerance_s=tolerance))
        paths[i]=a+b;paths.pop(j)
    return records
