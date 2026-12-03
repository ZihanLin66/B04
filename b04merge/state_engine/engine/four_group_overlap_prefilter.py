"""Recover periodic positions inside scheduling intervals joined by search."""
from bisect import bisect_left
from itertools import accumulate
from math import floor
from scheduling_group_density_prefilter import adjacent_cpi_bundles


def filter_four_groups(events,candidates,config):
    period=float(config['period_s'])
    eligible=sorted(set(map(int,candidates)))
    # A rejected CPI also breaks adjacency, even if the numerical gap tolerance
    # would otherwise bridge its interval.
    runs=[]
    for i in eligible:
        if not runs or i!=runs[-1][-1]+1:
            runs.append([])
        runs[-1].append(i)
    bundles=[]
    for run in runs:
        local=adjacent_cpi_bundles([events[i] for i in run],float(config.get('pulse_group_adjacency_cpi_fraction',0.25)),
            config.get('pulse_group_adjacency_reference_pulses'))
        bundles.extend([run[i] for i in members] for members in local)
    starts=[events[m[0]]['start_s'] for m in bundles]
    ends=[max(events[i]['end_s'] for i in m) for m in bundles]
    max_duration=max((end-start for start,end in zip(starts,ends)),default=0.)
    supports={}
    cpi_intervals=sorted((e['start_s'],e['end_s']) for e in events)
    cpi_starts=[start for start,_ in cpi_intervals]
    cpi_max_ends=list(accumulate((end for _,end in cpi_intervals),max))

    # 灰线贴 CPI 起点的容差 = 一个 CPI 时长的 1/6（CPI 时长 = 名义脉冲数 × 本对象 PRI 中位数）。
    # 配置里显式给出正数时以配置为准。
    native_pulses=int(config.get('max_pulses_per_CPI',16))
    pris=sorted(e['PRI_median_us'] for e in events
                if isinstance(e.get('PRI_median_us'),float) and e['PRI_median_us']==e['PRI_median_us']
                and e['PRI_median_us']>0)
    pri_reference=pris[len(pris)//2] if pris else None
    start_tolerance=float(config.get("four_group_cpi_start_tolerance_s",0.0) or 0.0)
    if start_tolerance<=0:
        start_tolerance=(native_pulses*pri_reference/1e6/6.0) if pri_reference else 0.0001
    group_start_tolerance=float(config.get("four_group_start_alignment_tolerance_s",0.001))

    grid_s = 0.2
    grid_tolerance_s = native_pulses * pri_reference / 1e6 if pri_reference else None

    def first_safe_anchor(lo,hi):
        tolerance=1e-12
        anchor=lo
        while anchor<hi-tolerance:
            next_anchor=anchor
            if grid_tolerance_s is not None:
                for position in range(4):
                    offset = position * period
                    time = anchor + offset
                    grid_index = floor((time + grid_tolerance_s + tolerance) / grid_s)
                    if time - grid_index * grid_s > grid_tolerance_s + tolerance:
                        grid_start = (grid_index + 1) * grid_s - grid_tolerance_s
                        next_anchor = max(next_anchor, grid_start - offset)
                if next_anchor > anchor + tolerance:
                    anchor = next_anchor
                    continue
            for position in range(4):
                offset=position*period
                t=anchor+offset
                prev=bisect_left(cpi_starts,t-start_tolerance-tolerance)-1
                if prev>=0 and cpi_max_ends[prev]>t+tolerance:
                    next_anchor=max(next_anchor,cpi_max_ends[prev]-offset)
            if next_anchor<=anchor+tolerance:
                return anchor
            anchor=next_anchor
        return None

    def extend(indices,lo,hi):
        if len(indices)==4:
            aligned_starts=[starts[idx]-position*period for position,idx in enumerate(indices)]
            earliest=min(aligned_starts)
            if lo-earliest<=group_start_tolerance+1e-12 and first_safe_anchor(
                    earliest,earliest+1e-9)==earliest:
                anchor=earliest
            else:
                anchor=first_safe_anchor(lo,hi)
            if anchor is None:
                return
            for position,idx in enumerate(indices):
                supports.setdefault(idx,set()).add(
                    (anchor+position*period,hi+position*period,lo,hi,indices))
            return
        shift=len(indices)*period
        first=max(indices[-1],bisect_left(starts,lo+shift-max_duration-1e-9))
        stop=bisect_left(starts,hi+shift)
        for j in range(first,stop):
            left=max(lo,starts[j]-shift)
            right=min(hi,ends[j]-shift)
            if right-left>1e-9:
                extend(indices+(j,),left,right)

    for i,(start,end) in enumerate(zip(starts,ends)):
        if end>start:
            extend((i,),start,end)
    candidates=set(map(int,candidates))
    rejected=set()
    records=[]
    for i,members in enumerate(bundles):
        support=sorted(supports.get(i,()))
        if not support:
            rejected.update(candidates.intersection(members))
        for event_id in members:
            records.append(dict(event_id=event_id,scheduling_group_id=i,start_s=starts[i],end_s=ends[i],
                member_CPI_count=len(members),accepted=bool(support),
                supported_intervals=[dict(candidate_start_s=a,candidate_end_s=b,shared_start_s=lo,
                    shared_end_s=hi,supporting_groups=list(groups)) for a,b,lo,hi,groups in support]))
    return rejected,records
