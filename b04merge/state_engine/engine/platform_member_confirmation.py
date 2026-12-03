"""Lock unambiguous receiver identities before examining unmatched members."""
import numpy as np
from chain_PRI_rules import pri_equal,pri_value

def sensors(event):return set(str(event.get('platforms','')).split('|'))-{''}

def amplitude_continuous(a,b,config):
    shared=sensors(a)&sensors(b)
    checks=[]
    for pf in shared:
        x=a.get('platform_pa_mean_dbm',{}).get(pf,np.nan)
        y=b.get('platform_pa_mean_dbm',{}).get(pf,np.nan)
        if np.isfinite(x) and np.isfinite(y):checks.append(abs(x-y)<float(config.get('overlap_PA_rise_db',10.)))
    return bool(checks) and all(checks)

def unique_pairs(events,left,right,config=None):
    options={a:[b for b in right if sensors(events[a])&sensors(events[b]) and
        (config is None or (amplitude_continuous(events[a],events[b],config) and
         pri_equal(pri_value(events[a],config),pri_value(events[b],config),config)))] for a in left}
    if config is not None and config.get('preserve_member_prefix_order',False):
        ordered_left=sorted(left,key=lambda i:events[i]['start_s'])
        ordered_right=sorted(right,key=lambda i:events[i]['start_s'])[:len(left)]
        # Existing slots precede extra candidates: 110, not 101.
        if len(ordered_right)==len(left) and all(b in options[a] for a,b in zip(ordered_left,ordered_right)):
            return list(zip(ordered_left,ordered_right))
    pairs=[]
    for a,choices in options.items():
        if len(choices)!=1:return None
        b=choices[0]
        if sum(b in x for x in options.values())!=1:return None
        pairs.append((a,b))
    return pairs

def confirm_platform_entry(events,left,window,config,raw_by_platform,amplitude=False):
    if not window or len(window)<int(config.get('overlap_min_rounds',2)):return None
    match_config=config if amplitude else None
    first=unique_pairs(events,left['members'],window[0]['members'],match_config)
    if first is None:return None
    matched={b for a,b in first};added=sorted(set(window[0]['members'])-matched)
    if not added:return None
    if amplitude:
        # Only a separated member entry can authorize this fallback. PRI
        # disagreement alone is not amplitude evidence of a new member.
        for head in added:
            differences=[]
            for old in left['members']:
                for pf in sensors(events[old])&sensors(events[head]):
                    x=events[old].get('platform_pa_mean_dbm',{}).get(pf,np.nan)
                    y=events[head].get('platform_pa_mean_dbm',{}).get(pf,np.nan)
                    if not np.isfinite(x) or not np.isfinite(y):return None
                    differences.append(abs(x-y)>=float(config.get('overlap_PA_rise_db',10.)))
            if not differences or not all(differences):return None
    # Every existing receiver identity is retained; no two-route reduction.
    old_routes={a:[a,b] for a,b in first};new_routes={i:[i] for i in added}
    links=list(first)
    for a,b in zip(window[:-1],window[1:]):
        active=[route[-1] for route in list(old_routes.values())+list(new_routes.values())]
        pairs=unique_pairs(events,active if config.get('preserve_member_prefix_order',False) else a['members'],b['members'],match_config)
        if pairs is None:return None
        mapping=dict(pairs);links.extend(pairs)
        for route in list(old_routes.values())+list(new_routes.values()):
            if route[-1] not in mapping:return None
            route.append(mapping[route[-1]])
    confirmed=[];unconfirmed=[];continuing=[];evidence=[]
    period=float(config['period_s'])
    for head,route in sorted(new_routes.items()):
        event=events[head];start=float(event['start_s']);checks=[]
        compatible=pri_equal(pri_value(event,config),pri_value(events[route[1]],config),config)
        width=float(event.get('pw_max_us',event.get('pw_median_us',np.nan)))
        compatible=bool(compatible and np.isfinite(width) and 0<width<float(config.get('search_head_pw_limit_us',1.)))
        predecessors=[]
        for i,previous in enumerate(events):
            if previous['start_s']>=start:break
            if not previous.get('candidate',True):continue
            if not sensors(previous)&sensors(event):continue
            if amplitude and not amplitude_continuous(previous,event,config):continue
            duration=float(previous.get('nominal_CPI_duration_us',np.nan))
            tol=duration*.5/1e6 if np.isfinite(duration) else .00025
            if abs(start-previous['start_s']-period)>tol:continue
            if pri_equal(pri_value(previous,config),pri_value(event,config),config):predecessors.append(i)
        for pf in sorted(sensors(event)):
            raw=None if raw_by_platform is None else raw_by_platform.get(pf)
            n=0 if raw is None else int(np.searchsorted(raw,start-1e-9)-np.searchsorted(raw,start-period))
            checks.append(dict(platform_id=pf,previous_window_start_s=start-period,
                previous_window_end_s=start,raw_pulses=n))
        active=bool(checks) and all(x['raw_pulses']>0 for x in checks)
        if predecessors:
            continuing.append(head);status='existing_same_platform_predecessor'
        elif active and compatible:
            confirmed.append(head);status='confirmed_new_cycle'
        else:
            unconfirmed.append(head);status='unconfirmed_period_origin'
        evidence.append(dict(head=head,route=route,status=status,
            identity_evidence='same_platform_amplitude_continuity' if amplitude else 'unique_shared_platform',
            initial_PRI_PW_compatible=compatible,same_platform_predecessors=predecessors,
            same_platform_history=checks))
    return dict(links=links,old_routes=list(old_routes.values()),new_routes=list(new_routes.values()),
        confirmed_heads=confirmed,unconfirmed_heads=unconfirmed,continuing_heads=continuing,evidence=evidence)
