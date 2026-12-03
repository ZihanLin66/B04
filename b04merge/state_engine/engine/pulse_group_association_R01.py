"""Associate scheduling groups first, then their same-sensor CPI members.

Member count, order and PRI may change. States are never used for association.
"""
from itertools import combinations
import numpy as np
from scheduling_group_density_prefilter import adjacent_cpis
from platform_member_confirmation import amplitude_continuous
from large_member_matching import match_large_members


def sensors(e):
    return set(str(e.get('platforms','')).split('|'))-{''}


def associate_pulse_groups(events,config):
    if not config.get('pulse_group_first_enabled',False):return [],[],{},{},{}
    period=float(config['period_s']);adj=float(config.get('pulse_group_adjacency_cpi_fraction',0.25))
    anchor_tol=float(config.get('pulse_group_start_tolerance_us',1000.))
    phase_tol=float(config.get('pulse_group_phase_tolerance_us',2.))
    limit=config.get('pulse_group_max_members',4)
    max_members=len(events) if limit is None else int(limit)
    def eligible(e):
        d=float(e.get('nominal_CPI_duration_us',np.nan));w=float(e.get('pw_max_us',e.get('pw_median_us',np.nan)))
        return bool(e.get('candidate',False) and not e.get('partial_only',True)
                    and np.isfinite(d) and d>0 and np.isfinite(w)
                    and 0<w<float(config.get('search_head_pw_limit_us',1.)) and sensors(e))
    ids=[i for i,e in enumerate(events) if eligible(e)]
    sequences=[];current=[];seen=set()
    for i in ids:
        fits=False
        if current:
            prev=events[current[-1]]
            # A receiver may observe several consecutive tasks in the same
            # scheduling group. Shared receivers do not merge those CPI members.
            distinct=not seen&sensors(events[i])
            fits=(adjacent_cpis(prev, events[i], adj, config.get('pulse_group_adjacency_reference_pulses')) and len(current)<max_members and
                  (config.get('pulse_group_allow_shared_sensor_members',True) or distinct))
        if current and not fits:sequences.append(current);current=[];seen=set()
        current.append(i);seen|=sensors(events[i])
    if current:sequences.append(current)
    frames=[];member_to_frame={}
    for fid,seq in enumerate(sequences):
        offsets=np.r_[0.,np.cumsum([events[i]['nominal_CPI_duration_us'] for i in seq[:-1]])]
        frame={'group_id':fid,'start_s':events[seq[0]]['start_s'],
            'end_s':max(events[i]['end_s'] for i in seq),'members':list(seq),
            'member_platforms':[events[i]['platforms'] for i in seq],
            'offsets_us':dict(zip(seq,map(float,offsets)))}
        frames.append(frame)
        for i in seq:member_to_frame[i]=fid
    def match(a,b):
        if max(len(a['members']),len(b['members']))>4 and not config.get('preserve_member_prefix_order',False):
            return match_large_members(a['members'],b['members'],events,period,anchor_tol,
                                      config.get('PA_new_chain_only',False))
        # Maximum same-platform correspondence; reject ambiguous fusion/splits.
        choices=[]
        def visit(pos,used,pairs,score):
            if pos==len(a['members']):choices.append((score,len(pairs),tuple(pairs)));return
            src=a['members'][pos];visit(pos+1,used,pairs,score)
            for dest in b['members']:
                common=sensors(events[src])&sensors(events[dest])
                if dest not in used and common:
                    visit(pos+1,used|{dest},pairs+[(src,dest)],score+len(common))
        visit(0,set(),[],0)
        best=max((x[0],x[1]) for x in choices)
        winners={x[2] for x in choices if (x[0],x[1])==best}
        if config.get('preserve_member_prefix_order',False) and len(winners)>1:
            # Unique receiver/amplitude identity precedes position. Otherwise
            # retain leading member slots rather than skipping an equal member.
            stable={pairs for pairs in winners if all(amplitude_continuous(events[x],events[y],config) for x,y in pairs)}
            if stable:winners=stable
            count=best[1]
            source_prefix=set(a['members'][:count]);destination_prefix=set(b['members'][:count])
            leading={pairs for pairs in winners if {x for x,y in pairs}==source_prefix and
                     {y for x,y in pairs}==destination_prefix}
            if leading:winners=leading
            if len(winners)>1:
                ordered={pairs for pairs in winners if
                    [y for x,y in sorted(pairs,key=lambda pair:events[pair[0]]['start_s'])]==
                    sorted([y for x,y in pairs],key=lambda i:events[i]['start_s'])}
                if ordered:winners=ordered
        if len(winners)==1:return list(next(iter(winners)))
        if config.get('PA_new_chain_only',False):
            # Amplitude is reserved for hypothesis testing in resolve_overlaps.
            # Resolve timing only inside the equally supported identity maps.
            # An exact period never overrides a uniquely identified receiver route.
            timed=[]
            for pairs in winners:
                errors=[abs(events[y]['start_s']-events[x]['start_s']-period)*1e6 for x,y in pairs]
                if errors and max(errors)<=anchor_tol:
                    timed.append((round(sum(errors),3),pairs))
            if timed:
                minimum=min(x[0] for x in timed)
                exact={x[1] for x in timed if x[0]==minimum}
                if len(exact)==1:return list(next(iter(exact)))
        if len(winners)==1:return list(next(iter(winners)))
        return None
    times=np.array([f['start_s'] for f in frames]);proposals=[]
    def link_rows(a,b,pairs,phase_us=0.):
        result=[]
        for src,dest in pairs:
            shift=b['offsets_us'][dest]-a['offsets_us'][src]+phase_us
            interval=(events[dest]['start_s']-events[src]['start_s'])*1e6
            result.append({'from_event':src,'to_event':dest,
                'shared_platforms':'|'.join(sorted(sensors(events[src])&sensors(events[dest]))),
                'source_PRI_us':float(events[src]['PRI_median_us']),
                'destination_PRI_us':float(events[dest]['PRI_median_us']),
                'offset_change_us':float(shift),'expected_interval_us':period*1e6+shift,
                'observed_interval_us':float(interval),
                'corrected_residual_us':float(abs(interval-period*1e6-shift))})
        return result
    for ai,a in enumerate(frames):
        lo=np.searchsorted(times,a['start_s']+period-anchor_tol/1e6)
        hi=np.searchsorted(times,a['start_s']+period+anchor_tol/1e6,side='right')
        for bi in range(lo,hi):
            if bi<=ai:continue
            b=frames[bi];pairs=match(a,b)
            if pairs is None:continue
            error=abs(b['start_s']-a['start_s']-period)*1e6
            proposals.append({'from_group':ai,'to_group':bi,'kind':'group_start_period',
                'phase_change_us':0.,'acceptance_residual_us':float(error),
                'tolerance_us':anchor_tol,'matches':pairs,'confirmation_group':-1,
                'links':link_rows(a,b,pairs)})
    # A common, temporary CPI-sized phase shift may return on the next round.
    # This is distinct from a permutation and requires multi-platform evidence.
    for ai,a in enumerate(frames):
        if len(a['members'])<2:continue
        extent=sum(events[i]['nominal_CPI_duration_us'] for i in a['members'])/1e6
        lo=np.searchsorted(times,a['start_s']+period-extent)
        hi=np.searchsorted(times,a['start_s']+period+extent,side='right')
        for bi in range(lo,hi):
            if bi<=ai:continue
            b=frames[bi]
            if abs(b['start_s']-a['start_s']-period)*1e6<=anchor_tol:continue
            pairs=match(a,b)
            if pairs is None or len(pairs)<2:continue
            raw_links=link_rows(a,b,pairs)
            phases=[x['observed_interval_us']-x['expected_interval_us'] for x in raw_links]
            phase=float(np.median(phases))
            if max(abs(x-phase) for x in phases)>phase_tol:continue
            durations=[events[i]['nominal_CPI_duration_us'] for i in a['members']+b['members']]
            quanta={sum(x) for n in range(1,min(4,len(durations))+1) for x in combinations(durations,n)}
            if min(abs(abs(phase)-q) for q in quanta)>phase_tol:continue
            clo=np.searchsorted(times,a['start_s']+2*period-anchor_tol/1e6)
            chi=np.searchsorted(times,a['start_s']+2*period+anchor_tol/1e6,side='right')
            confirmations=[]
            for ci in range(clo,chi):
                if ci<=bi:continue
                c=frames[ci];bc=match(b,c)
                if bc is None or len(bc)<2:continue
                valid=link_rows(b,c,bc,-phase)
                if max(x['corrected_residual_us'] for x in valid)<=phase_tol:
                    confirmations.append((max(x['corrected_residual_us'] for x in valid),ci,bc,valid))
            if not confirmations:continue
            err,ci,bc,valid=min(confirmations,key=lambda x:(x[0],x[1]))
            proposals.append({'from_group':ai,'to_group':bi,'kind':'temporary_group_phase',
                'phase_change_us':phase,'acceptance_residual_us':max(abs(x-phase) for x in phases),
                'tolerance_us':phase_tol,'matches':pairs,'confirmation_group':ci,
                'links':link_rows(a,b,pairs,phase),
                'confirmation_transition':{'from_group':bi,'to_group':ci,'kind':'temporary_phase_return',
                    'phase_change_us':-phase,'acceptance_residual_us':err,
                    'tolerance_us':phase_tol,'matches':bc,'confirmation_group':-1,'links':valid}})
    proposals.sort(key=lambda r:(-len(r['matches']),r['acceptance_residual_us'],r['from_group'],r['to_group']))
    nxt={};prev={};selected=[]
    for proposal in proposals:
        plan=[proposal]
        if 'confirmation_transition' in proposal:plan.append(proposal['confirmation_transition'])
        if any((r['from_group'] in nxt and nxt[r['from_group']]!=r['to_group']) or
               (r['to_group'] in prev and prev[r['to_group']]!=r['from_group']) for r in plan):continue
        for r in plan:
            a=r['from_group'];b=r['to_group']
            if nxt.get(a)==b:continue
            nxt[a]=b;prev[b]=a;selected.append(r)
    edge_map={};new_members=set();removed_members=set();transitions=[]
    for r in sorted(selected,key=lambda x:(x['from_group'],x['to_group'])):
        a=frames[r['from_group']];b=frames[r['to_group']];tid=len(transitions)
        matched_a={x[0] for x in r['matches']};matched_b={x[1] for x in r['matches']}
        uncertain=set()
        added=sorted(set(b['members'])-matched_b-uncertain);removed=sorted(set(a['members'])-matched_a-uncertain)
        new_members.update(added);removed_members.update(removed)
        row={k:v for k,v in r.items() if k not in ['confirmation_transition','matches']}
        row.update(transition_id=tid,source_start_s=a['start_s'],destination_start_s=b['start_s'],
            source_members=a['members'],destination_members=b['members'],
            source_platforms=a['member_platforms'],destination_platforms=b['member_platforms'],
            added_members=added,removed_members=removed)
        transitions.append(row)
        for link in r['links']:
            value=dict(link,evidence_id=-1,kind=r['kind'],proof_type='pulse_group',
                pulse_group_transition_id=tid,tolerance_us=r['tolerance_us'],
                acceptance_residual_us=r['acceptance_residual_us'])
            edge_map[(link['from_event'],link['to_event'])]=value
    audit={'groups':len(frames),'continuous_group_pairs':len(transitions),
        'groups_with_shared_sensor_members':sum(len(set(p for ps in f['member_platforms'] for p in ps.split('|')))<sum(len(ps.split('|')) for ps in f['member_platforms']) for f in frames),
        'matched_member_links':len(edge_map),'new_member_starts':len(new_members),
        'removed_member_ends':len(removed_members),
        'temporary_phase_transitions':sum(r['kind']!='group_start_period' for r in transitions)}
    control={'member_to_group':member_to_frame,'new_members':new_members,'removed_members':removed_members}
    return frames,transitions,edge_map,control,audit
