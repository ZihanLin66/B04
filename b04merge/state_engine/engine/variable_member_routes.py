"""Associate all observed members; births and endings do not fix task count."""
import numpy as np
from chain_PRI_rules import pri_equal,pri_value
from platform_member_confirmation import sensors,amplitude_continuous
from platform_chain_continuity import gap_traffic


def connection_periods(events,a,b,config):
    return max(1,int(round((events[b]['start_s']-events[a]['start_s'])/float(config['period_s']))))


def gap_checks(events,a,b,config,raw_by_platform,ids_by_platform):
    periods=connection_periods(events,a,b,config)
    if periods==1:return []
    if not config.get('allow_single_missing_group_in_fine',False) or periods-1>int(config.get('max_missing_groups_in_fine',7)):return None
    duration=float(events[a].get('nominal_CPI_duration_us',np.nan))
    tolerance=duration*.5 if np.isfinite(duration) else 250.
    checks=[]
    for pf in sensors(events[a])&sensors(events[b]):
        ta=events[a].get('platform_start_s',{}).get(pf,events[a]['start_s'])
        tb=events[b].get('platform_start_s',{}).get(pf,events[b]['start_s'])
        if abs(tb-ta-periods*float(config['period_s']))*1e6>tolerance:continue
        raw=None if raw_by_platform is None else raw_by_platform.get(pf)
        ids=None if ids_by_platform is None else ids_by_platform.get(pf)
        check=gap_traffic(events[a],events[b],pf,periods-1,config,raw,ids)
        if check['passed']:checks.append(check)
    return checks or None


def match_members(events,left,right,config,raw_by_platform=None,ids_by_platform=None):
    """Return a unique complete assignment, or retain ambiguity explicitly."""
    left=sorted(left,key=lambda i:events[i]['start_s'])
    right=sorted(right,key=lambda i:events[i]['start_s'])
    options={}
    for a in left:
        options[a]=[]
        for b in right:
            shared=sensors(events[a])&sensors(events[b])
            if not shared or not pri_equal(pri_value(events[a],config),pri_value(events[b],config),config):continue
            if gap_checks(events,a,b,config,raw_by_platform,ids_by_platform) is None:continue
            options[a].append(b)
    plans=[]
    def visit(k,used,pairs):
        if k==len(left):
            aidx=[left.index(a) for a,b in pairs];bidx=[right.index(b) for a,b in pairs]
            support=sum(len(sensors(events[a])&sensors(events[b])) for a,b in pairs)
            # Position resolves equally supported identities without assuming
            # that there are two members. For N matched members use N slots.
            holes=sum(aidx)+sum(bidx)-len(pairs)*(len(pairs)-1)
            inversions=sum(bidx[i]>bidx[j] for i in range(len(bidx)) for j in range(i+1,len(bidx)))
            # PA is binary supporting evidence among feasible assignments. A
            # change is a cost, never a forbidden edge or nearest-PA ranking.
            pa_conflicts=0
            for a,b in pairs:
                observed=any(np.isfinite(events[a].get('platform_pa_mean_dbm',{}).get(pf,np.nan)) and
                    np.isfinite(events[b].get('platform_pa_mean_dbm',{}).get(pf,np.nan))
                    for pf in sensors(events[a])&sensors(events[b]))
                pa_conflicts+=int(observed and not amplitude_continuous(events[a],events[b],config))
            gaps=sum(connection_periods(events,a,b,config)-1 for a,b in pairs)
            timing=sum(abs(events[b]['start_s']-events[a]['start_s']-connection_periods(events,a,b,config)*float(config['period_s'])) for a,b in pairs)
            score=(-support,-len(pairs),pa_conflicts,gaps,holes,inversions,round(timing*1e6,3))
            plans.append((score,tuple(pairs)));return
        a=left[k];visit(k+1,used,pairs)
        for b in options[a]:
            if b not in used:visit(k+1,used|{b},pairs+[(a,b)])
    visit(0,set(),[])
    best=min(score for score,pairs in plans)
    winners={pairs for score,pairs in plans if score==best}
    return list(next(iter(winners))) if len(winners)==1 else None


def resolve_member_window(events,left,window,config,raw_by_platform,ids_by_platform=None):
    """Represent observations and origin evidence without an extra state."""
    routes=[[i] for i in left['members']];active={i:k for k,i in enumerate(left['members'])}
    links=[];births=[];rounds=[];suspended_at_birth={}
    for frame in window:
        pairs=match_members(events,list(active),frame['members'],config,raw_by_platform,ids_by_platform)
        if pairs is None:
            return dict(resolved=False,links=[],routes=routes,births=births,
                rounds=rounds,reason='ambiguous_member_assignment')
        following={};matched=set();matched_sources={a for a,b in pairs}
        for a,b in pairs:
            k=active[a];routes[k].append(b);following[b]=k;matched.add(b);links.append((a,b))
        for b in frame['members']:
            if b in matched:continue
            suspended_at_birth[b]=[a for a in active if a not in matched_sources and
                connection_periods(events,a,b,config)>1 and sensors(events[a])&sensors(events[b]) and
                pri_equal(pri_value(events[a],config),pri_value(events[b],config),config)]
            k=len(routes);routes.append([b]);following[b]=k;births.append(k)
        dormant=[];expired=[]
        for a,k in active.items():
            if a in matched_sources:continue
            # Missing one observation is not an observed task ending. Retain
            # its last identity up to the existing configurable gap horizon.
            age=frame['start_s']-events[a]['start_s']
            horizon=(int(config.get('max_missing_groups_in_fine',7))+1)*float(config['period_s'])
            if age<=horizon+float(config.get('pulse_group_start_tolerance_us',1000.))/1e6:
                following[a]=k;dormant.append(a)
            else:expired.append(a)
        rounds.append(dict(group_id=frame['group_id'],observed_members=list(frame['members']),
            continuing_links=pairs,added_members=[i for i in frame['members'] if i not in matched],
            dormant_members=dormant,expired_members=expired,ended_members=[]))
        active=following
    confirmed=[];unconfirmed=[];continuing=[];evidence=[]
    successors=dict(links)
    period=float(config['period_s'])
    for k in births:
        route=routes[k];head=route[0];event=events[head];start=event['start_s']
        if len(route)<int(config.get('overlap_min_rounds',2)):
            evidence.append(dict(head=head,route=list(route),status='short_observed_fragment'));continue
        prior=[]
        for i,previous in enumerate(events):
            if previous['start_s']>=start:continue
            if not previous.get('candidate',True):continue
            if not sensors(previous)&sensors(event):continue
            # A predecessor already continuing into another member is not
            # available to authorize or inherit this candidate's period.
            if i in successors and successors[i]!=head:continue
            duration=float(previous.get('nominal_CPI_duration_us',np.nan))
            tolerance=duration*.5/1e6 if np.isfinite(duration) else .00025
            if abs(start-previous['start_s']-period)<=tolerance and pri_equal(pri_value(previous,config),pri_value(event,config),config):prior.append(i)
        checks=[]
        for pf in sensors(event):
            raw=raw_by_platform.get(pf) if raw_by_platform is not None else None
            count=0 if raw is None else int(np.searchsorted(raw,start-1e-9)-np.searchsorted(raw,start-period))
            checks.append(dict(platform_id=pf,raw_pulses=count))
        width=float(event.get('pw_max_us',event.get('pw_median_us',np.nan)))
        eligible=np.isfinite(width) and 0<width<float(config['search_head_pw_limit_us'])
        suspended=suspended_at_birth.get(head,[])
        if prior:continuing.append(head);status='existing_same_platform_predecessor'
        elif suspended:
            unconfirmed.append(head);status='unconfirmed_return_gap'
        elif eligible and checks and all(c['raw_pulses']>0 for c in checks):
            confirmed.append(head);status='confirmed_new_cycle'
        else:unconfirmed.append(head);status='unconfirmed_period_origin'
        evidence.append(dict(head=head,route=list(route),status=status,same_platform_predecessors=prior,
            suspended_predecessors=suspended,
            same_platform_history=checks,identity_evidence='variable_member_routes'))
    return dict(resolved=True,links=links,routes=routes,births=births,rounds=rounds,active_members=list(active),
        confirmed_heads=confirmed,unconfirmed_heads=unconfirmed,continuing_heads=continuing,evidence=evidence)
