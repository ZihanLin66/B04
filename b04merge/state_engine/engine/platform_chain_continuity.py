"""Per-receiver continuity checks after multi-receiver event association.

No truth labels are consumed here. A different receiver cannot bypass the
returning receiver's own missing-group and intervening-signal constraints.
"""
import numpy as np
from chain_PRI_rules import apply_chain_PRI_rules

def continuous_platform_support(sequence,slots,events,source,destination,excluded_platform):
    """A receiver's missing observations cannot veto another's observed route."""
    left=sequence.index(source);right=sequence.index(destination)
    interval=sequence[left:right+1]
    if right<=left or any(slots[b]-slots[a]!=1 for a,b in zip(interval[:-1],interval[1:])):return []
    common=None
    for eid in interval:
        receivers=set(str(events[eid]['platforms']).split('|'))-{''}
        common=receivers if common is None else common&receivers
    return sorted((common or set())-{str(excluded_platform)})

def gap_traffic(source,destination,platform,missing,config,raw,group_ids):
    pf=str(platform);short=missing<int(config.get('fine_gap_silence_min_missing',3))
    limit=config.get('short_gap_max_observed_groups') if short else 0
    if short:
        lo=float(source.get('platform_end_s',{}).get(pf,source['end_s']))
        hi=float(destination.get('platform_start_s',{}).get(pf,destination['start_s']))
    else:
        lo=float(source.get('platform_start_s',{}).get(pf,source['start_s']))+.4
        hi=float(destination.get('platform_start_s',{}).get(pf,destination['start_s']))-.4
    i=0 if raw is None else int(np.searchsorted(raw,lo+1e-9 if short else lo-1e-9,side='right' if short else 'left'))
    j=0 if raw is None else max(i,int(np.searchsorted(raw,hi-1e-9 if short else hi+1e-9,side='left' if short else 'right')))
    count=-1 if raw is None else j-i
    ids=[] if count==0 else (np.unique(group_ids[i:j]).astype(int).tolist() if group_ids is not None and count>0 else None)
    groups=-1 if ids is None else len(ids)
    passed=(True if limit is None else groups>=0 and groups<=int(limit)) if short else count==0
    return dict(platform_id=pf,window_start_s=lo,window_end_s=hi,raw_pulses=count,
                observed_group_count=groups,observed_group_ids=ids,max_observed_groups=limit,
                passed=bool(passed),closed_interval=not short,
                window_scope='entire_between_groups' if short else 'trim_0.4s_each_side')

def partition_platform_chains(sequence,slots,events,config,raw_by_platform,ids_by_platform,expected_interval,tolerance):
    platforms=sorted({p for i in sequence for p in str(events[i]['platforms']).split('|') if p})
    parts=[];breaks=[]
    for pf in platforms:
        positions=[k for k,i in enumerate(sequence) if pf in str(events[i]['platforms']).split('|')]
        current=[];restart=False
        for index in positions:
            eid=sequence[index]
            if current:
                prior_index=current[-1];a=sequence[prior_index];periods=slots[eid]-slots[a]
                if periods>1:
                    missing=periods-1
                    start_a=float(events[a].get('platform_start_s',{}).get(pf,events[a]['start_s']))
                    start_b=float(events[eid].get('platform_start_s',{}).get(pf,events[eid]['start_s']))
                    residual=abs(start_b-start_a-expected_interval(prior_index,index))*1e6
                    allowed=int(config.get('max_missing_groups_in_fine',1))
                    raw=None if raw_by_platform is None else raw_by_platform.get(pf)
                    ids=None if ids_by_platform is None else ids_by_platform.get(pf)
                    traffic=gap_traffic(events[a],events[eid],pf,missing,config,raw,ids)
                    timing_limit=tolerance(a,eid,periods)
                    reason=('missing_groups_disabled' if not config.get('allow_single_missing_group_in_fine',False) else
                            'too_many_missing_groups' if missing>allowed else
                            'timing_mismatch' if residual>timing_limit else
                            'intervening_signals' if not traffic['passed'] else '')
                    if reason:
                        parts.append(dict(platform_id=pf,events=[sequence[k] for k in current],restart=restart))
                        breaks.append(dict(platform_id=int(pf),from_event=a,to_event=eid,
                            from_start_s=start_a,to_start_s=start_b,missing_groups=missing,
                            residual_us=residual,tolerance_us=timing_limit,reason=reason,traffic=traffic))
                        current=[];restart=True
            current.append(index)
        if current:parts.append(dict(platform_id=pf,events=[sequence[k] for k in current],restart=restart))
    return parts,breaks

def classify_restart(ids,slots,events,platform,config,raw,horizon,global_force_search=False):
    pf=str(platform);original=list(ids);labels={i:0 for i in original};positions={i:slots[i]-slots[original[0]] for i in original}
    leading=[];ids=list(ids);tol=float(config.get('search_PRI_tolerance_us',.001))
    def head_ok(a,b):
        width=float(events[a].get('pw_max_us',events[a].get('pw_median_us',np.nan)))
        if not np.isfinite(width) or not 0<width<float(config['search_head_pw_limit_us']):return False
        if not config.get('require_search_first_tracking_PRI_match',False):return True
        x=float(events[a].get('PRI_median_us',np.nan));y=float(events[b].get('PRI_median_us',np.nan))
        return bool(np.isfinite(x) and np.isfinite(y) and x>0 and y>0 and abs(x-y)<=tol)
    while len(ids)>1 and not head_ok(ids[0],ids[1]):leading.append(ids.pop(0))
    guard=apply_chain_PRI_rules(ids,events,config);kept=guard['retained']
    result=dict(labels=labels,positions=positions,leading_search=leading,guard=guard,
                retained=kept,force_search=True,tail_coarse=False,strict_accepted=True)
    if not kept:return result
    for i in kept:positions[i]=slots[i]-slots[kept[0]]
    prefix=int(config.get('search_prefix_groups',1));coarse=int(config.get('coarse_prefix_groups',10));suffix=int(config.get('coarse_suffix_groups',2))
    last=positions[kept[-1]];tracking_slots=max(0,last-prefix+1)
    forced=global_force_search or guard['rejected'] or len(kept)<int(config['min_candidate_chain_groups_for_tracking'])
    full=not forced and tracking_slots>=coarse+suffix+int(config.get('minimum_fine_groups',1))
    anchor=float(events[kept[-1]].get('platform_start_s',{}).get(pf,events[kept[-1]]['start_s']))
    ws=anchor+float(config['period_s']);we=ws+float(config.get('tail_silence_window_s',.6))
    future=we<=horizon+1e-9
    count=-1 if raw is None else int(np.searchsorted(raw,we,side='left')-np.searchsorted(raw,ws,side='left'))
    quiet=bool(config.get('tail_silence_enabled',False) and future and count==0)
    tail=bool(full and future and not quiet)
    for k,i in enumerate(kept):
        pos=positions[i]
        labels[i]=0 if forced or k<prefix else (1 if pos-prefix<coarse or (tail and pos>=last-suffix+1) else 2)
    result.update(force_search=bool(forced),tail_coarse=tail,strict_accepted=bool(forced or full and future),
                  tail_window_start_s=ws,tail_window_end_s=we,tail_window_fully_observed=future,tail_signals=count)
    return result
