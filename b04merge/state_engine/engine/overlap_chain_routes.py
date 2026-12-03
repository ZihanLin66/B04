"""Resolve bounded multi-member overlaps with receiver constraints.

All observations of a fused CPI keep a single route. No state labels are read.
The two hypotheses are a continuing long route plus a short route, or two
successive routes whose lifetimes overlap. PRI and receiver evidence precede
the new route's initial uncorrected 0.4-second timing tie breaker.
"""
from itertools import product, permutations
import numpy as np
from platform_chain_continuity import gap_traffic
from chain_PRI_rules import pri_equal,pri_value
from rf_distribution_change import rf_change
from amplitude_chain_evidence import amplitude_rise
from platform_member_confirmation import confirm_platform_entry, amplitude_continuous, unique_pairs
from variable_member_routes import resolve_member_window, match_members, connection_periods, gap_checks
from bounded_memo import BoundedMemo

def resolve_overlaps(events,frames,nxt,prev,steps,config,raw_by_platform,ids_by_platform):
    if not config.get('resolve_overlapping_chain_members',False):return [],{}
    period=float(config['period_s']);anchor_tol=float(config.get('pulse_group_start_tolerance_us',1000.))/1e6
    times=np.array([f['start_s'] for f in frames]);member_frame={i:f for f in frames for i in f['members']}
    records=[];proofs={};seen=set();confirmed_heads=set()
    protected_members=set()
    dormant_history=set()
    local_rounds=int(config.get('overlap_confirmation_rounds',0))
    def following(frame):
        lo=np.searchsorted(times,frame['start_s']+period-anchor_tol)
        hi=np.searchsorted(times,frame['start_s']+period+anchor_tol,side='right')
        limit=config.get('pulse_group_max_members',4)
        choices=[frames[k] for k in range(lo,hi) if len(frames[k]['members'])>=1 and
                 (limit is None or len(frames[k]['members'])<=int(limit))]
        return choices[0] if len(choices)==1 else None
    def sensors(i):return set(str(events[i]['platforms']).split('|'))-{''}
    def raw_start(i,p):return float(events[i].get('platform_start_s',{}).get(p,events[i]['start_s']))
    def boundary_context(i,direction,count=None):
        result=[i];edges=prev if direction<0 else nxt
        for _ in range((int(config.get('max_missing_groups_in_fine',7))+2) if count is None else count-1):
            if result[-1] not in edges:break
            other=edges[result[-1]]
            if other in result:break
            result.append(other)
        return list(reversed(result)) if direction<0 else result
    route_cache=BoundedMemo(config['overlap_route_cache_limit']) if config.get('overlap_route_cache_limit',0)>0 else {}
    traffic_cache=BoundedMemo(config['overlap_traffic_cache_limit']) if config.get('overlap_traffic_cache_limit',0)>0 else {}
    def violations(route):
        cache_key=tuple(route)
        if cache_key in route_cache:return route_cache[cache_key]
        history={};bad=[]
        for i in route:
            for pf in sorted(sensors(i)):
                if pf in history:
                    a=history[pf]
                    periods=int(round((raw_start(i,pf)-raw_start(a,pf))/period))
                    if periods>1:
                        missing=periods-1
                        raw=None if raw_by_platform is None else raw_by_platform.get(pf)
                        ids=None if ids_by_platform is None else ids_by_platform.get(pf)
                        traffic_key=(a,i,pf,missing)
                        if traffic_key not in traffic_cache:
                            traffic_cache[traffic_key]=gap_traffic(events[a],events[i],pf,missing,config,raw,ids)
                        traffic=traffic_cache[traffic_key]
                        if missing>int(config.get('max_missing_groups_in_fine',7)) or not traffic['passed']:
                            bad.append(dict(platform_id=pf,from_event=a,to_event=i,missing_groups=missing,traffic=traffic))
                history[pf]=i
        route_cache[cache_key]=bad
        return bad
    def pri_cost(links):
        tol=float(config.get('chain_PRI_tolerance_us',.001));cost=0
        for a,b in links:
            cost+=int(not pri_equal(pri_value(events[a],config),pri_value(events[b],config),config,tol))
        return cost
    def established_head(i):
        visited=set()
        while i in prev and i not in visited:
            if i in confirmed_heads:return i
            visited.add(i);i=prev[i]
        return i if i in confirmed_heads else None
    confirmation_status={}
    def already_confirmed(i):
        if i in confirmation_status:return confirmation_status[i]
        known=established_head(i) is not None
        # A genuinely new amplitude discontinuity may start a later cycle on
        # a previously tracked route; stable continuation cannot restart it.
        jump=i in prev and amplitude_rise(events,[prev[i]],i,config)['triggered']
        confirmation_status[i]=known and not jump
        return confirmation_status[i]
    def indistinguishable(frame):
        ids=frame['members'];first=events[ids[0]]
        for i in ids[1:]:
            other=events[i]
            if sensors(i)!=sensors(ids[0]):return False
            if not pri_equal(pri_value(first,config),pri_value(other,config),config):return False
            if abs(float(first.get('pw_median_us',0))-float(other.get('pw_median_us',0)))>.1:return False
            for pf in sensors(i):
                a=first.get('platform_pa_mean_dbm',{}).get(pf,np.nan)
                b=other.get('platform_pa_mean_dbm',{}).get(pf,np.nan)
                if np.isfinite(a) and np.isfinite(b) and abs(a-b)>=float(config.get('overlap_PA_rise_db',10.)):return False
        return True
    for left in frames:
        confirmation_status.clear()
        if not local_rounds and len(left['members'])!=1:continue
        cursor=following(left)
        if cursor is None or len(cursor['members'])<2:continue
        if local_rounds:
            start=max(left['members'],key=lambda i:(len(boundary_context(i,-1,30)),-events[i]['start_s']))
            prefix=boundary_context(start,-1)
            structural=(len(left['members'])!=len(cursor['members']) or
                {events[i]['platforms'] for i in left['members']}!={events[i]['platforms'] for i in cursor['members']})
            amplitude=any(not already_confirmed(i) and amplitude_rise(events,prefix,i,config)['triggered'] for i in cursor['members'])
            if len(left['members'])>1 and not structural and not amplitude:continue
        else:
            start=left['members'][0];prefix=boundary_context(start,-1)
        middle=[]
        while cursor is not None and len(cursor['members'])>=2:
            middle.append(cursor)
            if local_rounds and len(middle)>=local_rounds:
                cursor=None;break
            cursor=following(cursor)
        if not middle:continue
        opened=cursor is None
        if not local_rounds and (len(middle)>12 or opened or len(cursor['members'])!=1):
            records.append(dict(left_group=left['group_id'],right_group=cursor['group_id'] if cursor is not None else -1,
                overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                overlap_end_s=middle[-1]['start_s'],selected=False,best_plan=None,
                unresolved_reason='overlap_window_limit' if len(middle)>12 else 'incomplete_overlap',alternative_count=0))
            continue
        right=cursor
        key=(left['group_id'],tuple(f['group_id'] for f in middle))
        if key in seen:continue
        seen.add(key)
        end=right['members'][0] if right is not None else None
        suffix=[end] if end is not None else []
        if local_rounds and config.get('variable_member_routes',False) and (
                len(left['members'])>1 or any(len(f['members'])>2 for f in middle)):
            # A sliding window must inherit suspended identities from previous
            # windows, rather than recreate them as births when they return.
            horizon=(int(config.get('max_missing_groups_in_fine',7))+1)*period
            dormant_history={a for a in dormant_history if left['start_s']-events[a]['start_s']<=horizon+anchor_tol}
            seeds=[]
            for a in dormant_history:
                if a in left['members'] or events[a]['start_s']>=left['start_s']-anchor_tol:continue
                successor=nxt.get(a)
                if successor is not None and events[successor]['start_s']<=left.get('end_s',left['start_s'])+anchor_tol:continue
                seeds.append(a)
            context=dict(left,members=list(left['members'])+sorted(seeds,key=lambda a:events[a]['start_s']))
            member_plan=resolve_member_window(events,context,middle,config,raw_by_platform,ids_by_platform)
            for round_info in member_plan['rounds']:
                dormant_history.update(round_info.get('dormant_members',[]))
            if member_plan['resolved'] and right is not None:
                exit_pairs=match_members(events,member_plan['active_members'],right['members'],config,raw_by_platform,ids_by_platform)
                if exit_pairs is not None:
                    member_plan['links'].extend(exit_pairs)
                    for a,b in exit_pairs:
                        for route in member_plan['routes']:
                            if route[-1]==a:route.append(b);break
            record=dict(left_group=left['group_id'],right_group=right['group_id'] if right else -1,
                overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                overlap_end_s=middle[-1]['start_s'],selected=member_plan['resolved'],
                best_plan=dict(hypothesis='variable_member_routes',links=member_plan['links'],
                    old_members=[],new_members=[],member_routes=member_plan['routes'],
                    round_members=member_plan['rounds']),confirmation_rounds_used=len(middle),
                window_open=opened,unresolved_reason=member_plan.get('reason',''),
                confirmed_new_heads=member_plan.get('confirmed_heads',[]),
                unconfirmed_origin_heads=member_plan.get('unconfirmed_heads',[]),
                continuing_heads=member_plan.get('continuing_heads',[]),
                preserved_old_routes=member_plan['routes'][:len(context['members'])],
                member_entry_evidence=member_plan.get('evidence',[]))
            records.append(record)
            if not member_plan['resolved']:continue
            destinations={b for a,b in member_plan['links']}|set(member_plan['confirmed_heads'])
            affected=set(left['members'])|{i for frame in middle[:-1] for i in frame['members']}
            if right is not None:affected.update(middle[-1]['members'])
            for a,b in list(nxt.items()):
                if a in affected or b in destinations:
                    nxt.pop(a,None);prev.pop(b,None);steps.pop((a,b),None)
            confirmed_heads.update(member_plan['confirmed_heads'])
            for a,b in member_plan['links']:
                periods=connection_periods(events,a,b,config)
                nxt[a]=b;prev[b]=a;steps[(a,b)]=periods
                fa=member_frame[a];fb=member_frame[b];shift=fb['offsets_us'][b]-fa['offsets_us'][a]
                proofs[(a,b)]=dict(expected_interval_us=periods*period*1e6+shift,
                    corrected_residual_us=abs((events[b]['start_s']-events[a]['start_s'])*1e6-periods*period*1e6-shift),
                    offset_change_us=float(shift),tolerance_us=anchor_tol*1e6,evidence_id=-1,
                    kind='variable_member_routes',proof_type='overlap_route',pulse_group_transition_id=-1,
                    periods=periods,gap_checks=gap_checks(events,a,b,config,raw_by_platform,ids_by_platform))
            continue
        if local_rounds and config.get('protect_confirmed_member_routes',False):
            # Extend established identities through this local window, including
            # its single-member exit. A longer low-amplitude route cannot claim
            # the exit of an already confirmed high-amplitude member.
            active=set(left['members'])&protected_members
            protected_links=[]
            for frame in middle+([right] if right is not None else []):
                matches={}
                for a in active:
                    choices=[b for b in frame['members'] if
                        amplitude_continuous(events[a],events[b],config) and
                        pri_equal(pri_value(events[a],config),pri_value(events[b],config),config)]
                    if choices:
                        support=max(len(sensors(a)&sensors(b)) for b in choices)
                        choices=[b for b in choices if len(sensors(a)&sensors(b))==support]
                    if len(choices)==1:matches[a]=choices[0]
                pairs=[(a,b) for a,b in matches.items() if list(matches.values()).count(b)==1]
                if config.get('preserve_member_prefix_order',False):
                    ordered_pairs=unique_pairs(events,list(active),frame['members'],config)
                    if ordered_pairs is not None:pairs=ordered_pairs
                protected_links.extend(pairs);active={b for a,b in pairs}
                if not active:break
            if protected_links:
                for a,b in protected_links:
                    old=nxt.pop(a,None)
                    if old is not None:prev.pop(old,None);steps.pop((a,old),None)
                    old=prev.pop(b,None)
                    if old is not None:nxt.pop(old,None);steps.pop((old,b),None)
                    nxt[a]=b;prev[b]=a;steps[(a,b)]=1
                    protected_members.update([a,b])
                    fa=member_frame[a];fb=member_frame[b]
                    shift=fb['offsets_us'][b]-fa['offsets_us'][a]
                    proofs[(a,b)]=dict(expected_interval_us=period*1e6+shift,
                        corrected_residual_us=abs((events[b]['start_s']-events[a]['start_s'])*1e6-period*1e6-shift),
                        offset_change_us=float(shift),tolerance_us=anchor_tol*1e6,evidence_id=-1,
                        kind='confirmed_member_continuation',proof_type='overlap_route',pulse_group_transition_id=-1)
                records.append(dict(left_group=left['group_id'],right_group=right['group_id'] if right else -1,
                    overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                    overlap_end_s=middle[-1]['start_s'],selected=True,
                    best_plan=dict(hypothesis='confirmed_member_continuation',links=protected_links,old_members=[],new_members=[]),
                    confirmation_rounds_used=len(middle),window_open=opened,
                    unresolved_reason='preserve_confirmed_member_continuity'))
                continue
        if local_rounds and config.get('platform_member_entry_first',False):
            entry=confirm_platform_entry(events,left,middle,config,raw_by_platform)
            amplitude_entry=False
            if entry is None and config.get('amplitude_member_entry_first',False):
                entry=confirm_platform_entry(events,left,middle,config,raw_by_platform,amplitude=True)
                amplitude_entry=entry is not None
            if entry is not None:
                entry_kind='amplitude_member_entry' if amplitude_entry else 'platform_member_entry'
                plan=dict(hypothesis=entry_kind,links=entry['links'],
                    old_members=[i for route in entry['old_routes'] for i in route[1:]],
                    new_members=[route[0] for route in entry['new_routes']])
                records.append(dict(left_group=left['group_id'],right_group=right['group_id'] if right else -1,
                    overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                    overlap_end_s=middle[-1]['start_s'],selected=True,best_plan=plan,
                    confirmation_rounds_used=len(middle),window_open=opened,alternative_count=1,
                    platform_decisive=True,confirmed_new_heads=entry['confirmed_heads'],
                    unconfirmed_origin_heads=entry['unconfirmed_heads'],continuing_heads=entry['continuing_heads'],
                    preserved_old_routes=entry['old_routes'],member_entry_evidence=entry['evidence']))
                confirmed_heads.update(entry['confirmed_heads'])
                if entry['confirmed_heads']:
                    protected_members.update(i for route in entry['old_routes']+entry['new_routes'] for i in route)
                affected={a for a,b in entry['links']};destinations={b for a,b in entry['links']}
                destinations.update(entry['confirmed_heads'])
                for a,b in list(nxt.items()):
                    if a in affected or b in destinations:
                        nxt.pop(a,None);prev.pop(b,None);steps.pop((a,b),None)
                for a,b in entry['links']:
                    nxt[a]=b;prev[b]=a;steps[(a,b)]=1
                    fa=member_frame[a];fb=member_frame[b]
                    shift=fb['offsets_us'][b]-fa['offsets_us'][a]
                    proofs[(a,b)]=dict(expected_interval_us=period*1e6+shift,
                        corrected_residual_us=abs((events[b]['start_s']-events[a]['start_s'])*1e6-period*1e6-shift),
                        offset_change_us=float(shift),tolerance_us=anchor_tol*1e6,evidence_id=-1,
                        kind=entry_kind,proof_type='overlap_route',pulse_group_transition_id=-1)
                continue
        if local_rounds and indistinguishable(left) and all(indistinguishable(f) for f in middle) and not any(amplitude_rise(events,prefix,i,config)['triggered'] for i in middle[0]['members']):
            records.append(dict(left_group=left['group_id'],right_group=right['group_id'] if right is not None else -1,
                overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                overlap_end_s=middle[-1]['start_s'],selected=False,best_plan=None,
                unresolved_reason='indistinguishable_members_keep_timing',alternative_count=0,
                confirmation_rounds_used=len(middle),window_open=opened))
            continue
        base_prefix=violations(prefix);base_suffix=violations(suffix)
        baseline={(x['platform_id'],x['from_event'],x['to_event']) for x in base_prefix+base_suffix}
        plans=[]
        options=[list(permutations(f['members'],2)) for f in middle]
        combinations_count=1
        for choices in options:combinations_count*=len(choices)
        if combinations_count>int(config.get('overlap_max_assignments',4096)) and not local_rounds:
            records.append(dict(left_group=left['group_id'],right_group=right['group_id'] if right is not None else -1,
                overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                overlap_end_s=middle[-1]['start_s'],selected=False,best_plan=None,
                unresolved_reason='assignment_limit',alternative_count=combinations_count))
            continue
        for choices in product(*options):
            old=[pair[0] for pair in choices]
            new=[pair[1] for pair in choices]
            for hypothesis in ['long_plus_short','successive_overlap']:
                if hypothesis=='successive_overlap' and len(middle)<int(config.get('overlap_min_rounds',2)):continue
                if local_rounds and hypothesis=='successive_overlap' and already_confirmed(new[0]):continue
                old_route=prefix+old+(suffix if hypothesis=='long_plus_short' else [])
                new_route=new+(suffix if hypothesis=='successive_overlap' else [])
                links=list(zip([start]+old,old+(suffix if hypothesis=='long_plus_short' else [])))
                links+=list(zip(new,new[1:]+(suffix if hypothesis=='successive_overlap' else [])))
                if any(not sensors(a)&sensors(b) for a,b in links):continue
                bad=[r for route in [old_route,new_route] for r in violations(route)
                     if (r['platform_id'],r['from_event'],r['to_event']) not in baseline]
                new_pairs=list(zip(new,new[1:]))
                if hypothesis=='successive_overlap' and end is not None:new_pairs.append((new[-1],end))
                errors=[abs(events[b]['start_s']-events[a]['start_s']-period)*1e6 for a,b in new_pairs]
                new_timing=sum(errors);head_timing=errors[0] if errors else 0.
                score=(len(bad),pri_cost(links),-sum(len(sensors(a)&sensors(b)) for a,b in links),
                       round(head_timing,3),round(new_timing,3))
                old_head_error=abs(events[old[0]]['start_s']-events[start]['start_s']-period)*1e6
                plans.append(dict(old_head_timing_error_us=old_head_error,hypothesis=hypothesis,old_members=old,new_members=new,links=links,
                                  violations=bad,score=score,new_route_head_timing_error_us=head_timing,
                                  new_route_timing_error_us=new_timing))
        if not plans:
            records.append(dict(left_group=left['group_id'],right_group=right['group_id'] if right is not None else -1,
                overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
                overlap_end_s=middle[-1]['start_s'],selected=False,best_plan=None,
                unresolved_reason='no_feasible_member_maps',alternative_count=0))
            continue
        pool=plans;platform_decisive=False
        if config.get('overlap_platform_first',False):
            feasible=[p for p in plans if not p['violations']]
            if feasible:
                strongest=min(p['score'][2] for p in feasible)
                pool=[p for p in feasible if p['score'][2]==strongest]
                platform_decisive=len({p['hypothesis'] for p in pool})==1
        rf_evidence=dict(changed=False)
        pa_evidence=[];pa_pool=[];amplitude_cache={}
        if config.get('overlap_PA_fallback_enabled',False):
            feasible=[p for p in pool if not p['violations']]
            if feasible:
                pri_best=min(p['score'][1] for p in feasible)
                pool=[p for p in feasible if p['score'][1]==pri_best]
                other_decisive=len({p['hypothesis'] for p in pool})==1
                if not other_decisive:
                    for p in pool:
                        if p['hypothesis']!='successive_overlap':continue
                        head=p['new_members'][0]
                        if head not in amplitude_cache:
                            amplitude_cache[head]=amplitude_rise(events,prefix,head,config)
                            pa_evidence.append(amplitude_cache[head])
                        evidence=amplitude_cache[head]
                        if evidence['triggered']:pa_pool.append(p)
        pa_triggered=bool(pa_pool)
        if config.get('overlap_RF_distribution_enabled',False) and not platform_decisive:
            window=int(config.get('overlap_RF_window_groups',16))
            before_window=int(config.get('overlap_RF_before_groups',window))
            after_window=int(config.get('overlap_RF_after_groups',window))
            rf_evidence=rf_change(events,boundary_context(start,-1,before_window),boundary_context(end,1,after_window),config)
        ranked=[p for p in pool if p['hypothesis']=='successive_overlap'] if rf_evidence['changed'] else pool
        if pa_triggered:ranked=pa_pool
        if not ranked:ranked=pool
        ranked.sort(key=lambda p:p['score']);best=ranked[0]
        # Do not guess when all plans violate receiver evidence or when the
        # evidence/timing priorities still leave more than one route assignment.
        winners=[p for p in ranked if p['score']==best['score']]
        # This correction is triggered by receiver discontinuity. PRI ranks
        # the competing routes inside such a block; it does not independently
        # rewrite unrelated blocks where the existing route has no conflict.
        discriminates=any(p['violations'] for p in plans)
        viable_long=[p for p in pool if p['hypothesis']=='long_plus_short' and not p['violations']]
        # One rejected assignment does not invalidate the entire long-route
        # hypothesis. Preserve existing links whenever any such route survives.
        valid=best['score'][0]==0 and len(winners)==1 and (discriminates or rf_evidence['changed'] or platform_decisive or pa_triggered) and (not viable_long or rf_evidence['changed'] or pa_triggered)
        valid=valid and (not rf_evidence['changed'] or best['hypothesis']=='successive_overlap')
        continuation_repair=False
        if config.get('require_overlap_new_chain_confirmation',False) and any(len(f['members'])>2 for f in middle) and viable_long and not (pa_triggered or rf_evidence['changed'] or (valid and best['hypothesis']=='successive_overlap')):
            # Without evidence of a new task, retain a feasible continuing route.
            # Repair local cross-connections only if identity/PRI and timing
            # determine a unique complete long-route hypothesis.
            existing=[p for p in viable_long if all(nxt.get(a)==b for a,b in p['links'])]
            def continuation_score(p):
                return p['score'][:3]+(round(p['old_head_timing_error_us'],3),)+p['score'][3:]
            if existing:
                best=min(existing,key=continuation_score);valid=False
            else:
                ordered=sorted(viable_long,key=continuation_score)
                equal=[p for p in ordered if continuation_score(p)==continuation_score(ordered[0])]
                if len(equal)==1:
                    best=ordered[0];valid=True;continuation_repair=True
                else:
                    valid=False

        record=dict(left_group=left['group_id'],right_group=right['group_id'] if right is not None else -1,
            overlap_groups=[f['group_id'] for f in middle],overlap_start_s=middle[0]['start_s'],
            overlap_end_s=middle[-1]['start_s'],selected=valid,best_plan=best,
            continuation_repair=continuation_repair,window_open=opened,
            confirmation_rounds_used=len(middle),
            alternative_count=len(plans),tied_best=len(winners),
            platform_decisive=platform_decisive,platform_supported_plan_count=len(pool),
            viable_long_route_count=len(viable_long),
            preserved_long_route=bool(viable_long) and not valid,
            RF_distribution_evidence=rf_evidence,
            amplitude_fallback_triggered=pa_triggered,amplitude_evidence=pa_evidence,
            viable_long_route_example=viable_long[0] if viable_long else None,
            rejected_long_hypotheses=[p for p in plans if p['hypothesis']=='long_plus_short' and p['violations']][:2])
        records.append(record)
        if not valid:continue
        affected={start}|set(best['old_members'])|set(best['new_members'])
        destinations=set(suffix)|set(best['old_members'])|set(best['new_members'])
        if local_rounds and opened:
            affected.discard(best['old_members'][-1]);affected.discard(best['new_members'][-1])
        if best['hypothesis']=='successive_overlap':
            confirmed_heads.add(best['new_members'][0])
            protected_members.update({start}|set(best['old_members'])|set(best['new_members']))
        for a,b in list(nxt.items()):
            if a in affected or b in destinations:
                nxt.pop(a,None);prev.pop(b,None);steps.pop((a,b),None)
        for a,b in best['links']:
            nxt[a]=b;prev[b]=a;steps[(a,b)]=1
            fa=member_frame[a];fb=member_frame[b]
            shift=fb['offsets_us'][b]-fa['offsets_us'][a]
            proofs[(a,b)]=dict(expected_interval_us=period*1e6+shift,
                corrected_residual_us=abs((events[b]['start_s']-events[a]['start_s'])*1e6-period*1e6-shift),
                offset_change_us=float(shift),tolerance_us=anchor_tol*1e6,evidence_id=-1,
                kind='overlap_route',proof_type='overlap_route',pulse_group_transition_id=-1)
    if local_rounds:
        # Detection scope may span a long overlap, but confirmation evidence
        # above is strictly bounded to the first four rounds of each episode.
        for row in records:
            scope=list(row['overlap_groups'])
            cursor=following(frames[scope[-1]]) if scope else None
            while cursor is not None and len(cursor['members'])>=2:
                scope.append(cursor['group_id']);cursor=following(cursor)
            if cursor is not None:scope.append(cursor['group_id'])
            row['guard_groups']=scope
    return records,proofs
