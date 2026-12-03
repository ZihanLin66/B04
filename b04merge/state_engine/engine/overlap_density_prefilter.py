"""Prune short candidate sequences by interval overlap at +0.4 seconds."""
import numpy as np


def filter_overlap_sequences(events,candidates,raw_by_platform,ids_by_platform,config,horizon):
    candidates=np.asarray(candidates,dtype=int)
    if not len(candidates):return set(),[]
    starts=np.array([events[i]['start_s'] for i in candidates])
    ends=np.array([events[i]['end_s'] for i in candidates])
    assert (np.diff(starts)>=0).all()
    period=float(config.get('period_s',.4));max_duration=float((ends-starts).max())
    successors=[[] for _ in candidates];predecessors=[[] for _ in candidates]
    sensors=[set(events[i]['platforms'].split('|'))-{''} for i in candidates]
    for a in range(len(candidates)):
        lo=np.searchsorted(starts,starts[a]+period-max_duration-1e-9)
        hi=np.searchsorted(starts,ends[a]+period+1e-9,side='right')
        for b in range(max(a+1,lo),hi):
            if sensors[a]&sensors[b] and ends[b]>=starts[a]+period-1e-9:
                successors[a].append(b);predecessors[b].append(a)
    backward=np.ones(len(candidates),dtype=int);forward=backward.copy()
    for b in range(len(candidates)):
        if predecessors[b]:backward[b]=1+max(backward[a] for a in predecessors[b])
    for a in range(len(candidates)-1,-1,-1):
        if successors[a]:forward[a]=1+max(forward[b] for b in successors[a])
    length=backward+forward-1;rejected=set();audit=[]
    half=float(config.get('min_chain_density_window_s',2.))/2
    low,high=config.get('min_chain_density_boundaries',[5.,15.]);levels=config.get('min_chain_density_lengths',[3,5,8])
    for k,i in enumerate(candidates):
        # Existing density convention: count all segmented raw groups, not only candidates.
        center=(events[i]['start_s']+events[i]['end_s'])/2
        lo=max(0.,center-half);hi=min(float(horizon),center+half);checks=[]
        for pf in sorted(sensors[k]):
            raw=raw_by_platform.get(pf);group_ids=ids_by_platform.get(pf)
            assert raw is not None and group_ids is not None and hi>lo
            a=np.searchsorted(raw,lo);b=np.searchsorted(raw,hi)
            groups=len(np.unique(group_ids[a:b]));density=groups/(hi-lo)
            threshold=int(levels[0] if density<=low else levels[1] if density<=high else levels[2])
            checks.append((pf,density,threshold,groups))
        threshold=min(c[2] for c in checks);accepted=bool(length[k]>=threshold)
        if not accepted:rejected.add(int(i))
        audit.append(dict(event_id=int(i),start_s=float(starts[k]),end_s=float(ends[k]),
            continuous_groups=int(length[k]),backward_groups=int(backward[k]),forward_groups=int(forward[k]),
            minimum_groups=threshold,accepted=accepted,density_checks=checks))
    return rejected,audit
