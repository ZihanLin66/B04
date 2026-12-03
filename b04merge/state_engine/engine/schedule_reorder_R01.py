"""Label-blind three-round evidence for a permutation of adjacent radar CPIs.

No state labels, predictions or target identifiers participate in detection.
Call once per isolated instance, with fused groups in increasing TOA order.
"""
from itertools import permutations
import numpy as np


def platforms(e):
    return set(str(e.get('platforms','')).split('|'))-{''}


def detect_schedule_reorders(events, config):
    if not config.get('schedule_reorder_enabled',False):return [],{},{}
    period=float(config['period_s'])
    adjacency=float(config.get('schedule_bundle_adjacency_us',250.))
    base_window=float(config.get('schedule_frame_query_us',1000.))/1e6
    pri_tol=float(config.get('search_PRI_tolerance_us',.001))
    max_tasks=int(config.get('schedule_max_tasks',4))
    def eligible(e):
        d=float(e.get('nominal_CPI_duration_us',np.nan))
        w=float(e.get('pw_max_us',e.get('pw_median_us',np.nan)))
        return bool(e.get('candidate',False) and not e.get('partial_only',True)
                    and platforms(e) and np.isfinite(d) and d>0
                    and np.isfinite(w) and 0<w<float(config.get('search_head_pw_limit_us',1.)))
    ids=[i for i,e in enumerate(events) if eligible(e)]
    bundles={k:[] for k in range(2,max_tasks+1)}
    for pos,a in enumerate(ids):
        seq=[a];seen=platforms(events[a]).copy()
        for b in ids[pos+1:pos+max_tasks]:
            last=events[seq[-1]];e=events[b]
            gap=(e['start_s']-last['start_s'])*1e6-last['nominal_CPI_duration_us']
            if abs(gap)>adjacency or seen&platforms(e):break
            seq.append(b);seen|=platforms(e);bundles[len(seq)].append(tuple(seq))
    indexes={k:np.array([events[x[0]]['start_s'] for x in v]) for k,v in bundles.items()}
    def following(seq):
        times=indexes[len(seq)];center=events[seq[0]]['start_s']+period
        lo=np.searchsorted(times,center-base_window);hi=np.searchsorted(times,center+base_window,side='right')
        return bundles[len(seq)][lo:hi]
    def matching(a,b):
        found=[]
        for perm in permutations(range(len(b))):
            good=True
            for i,j in enumerate(perm):
                x=events[a[i]];y=events[b[j]]
                px=float(x.get('PRI_median_us',np.nan));py=float(y.get('PRI_median_us',np.nan))
                if not platforms(x)&platforms(y) or not np.isfinite(px+py) or abs(px-py)>pri_tol:
                    good=False;break
            if good:found.append(perm)
            if len(found)>1:return None
        return found[0] if len(found)==1 else None
    def offsets(seq):
        return np.r_[0.,np.cumsum([events[i]['nominal_CPI_duration_us'] for i in seq[:-1]])]
    def errors(a,b,perm):
        oa=offsets(a);ob=offsets(b);links=[]
        for i,j in enumerate(perm):
            x=a[i];y=b[j];shift=float(ob[j]-oa[i])
            observed=(events[y]['start_s']-events[x]['start_s'])*1e6
            residual=abs(observed-period*1e6-shift)
            links.append({'from_event':int(x),'to_event':int(y),'source_offset_us':float(oa[i]),
                'destination_offset_us':float(ob[j]),'offset_change_us':shift,
                'observed_interval_us':float(observed),'expected_interval_us':period*1e6+shift,
                'corrected_residual_us':float(residual),
                'shared_platforms':'|'.join(sorted(platforms(events[x])&platforms(events[y])))})
        return links
    stable=[];pairs=[]
    for n,seqs in bundles.items():
        identity=tuple(range(n))
        for a in seqs:
            for b in following(a):
                perm=matching(a,b)
                if perm is None:continue
                links=errors(a,b,perm)
                if perm==identity:
                    stable.extend(x['corrected_residual_us'] for x in links
                                  if x['corrected_residual_us']<=adjacency)
                else:pairs.append((a,b,perm,links))
    floor=float(config.get('schedule_residual_floor_us',2.))
    cap=float(config.get('schedule_residual_cap_us',250.))
    # Stable, same-order observations calibrate tolerance; never consult truth.
    minimum_samples=int(config.get('schedule_calibration_min_samples',30))
    estimated=5.*float(np.percentile(stable,99))+.001 if len(stable)>=minimum_samples else floor
    tolerance=max(floor,min(cap,estimated))
    proposals=[]
    for a,b,perm,links in pairs:
        if max(x['corrected_residual_us'] for x in links)>tolerance:continue
        confirms=[]
        for c in following(b):
            identity=tuple(range(len(b)))
            if matching(b,c)!=identity:continue
            future=errors(b,c,identity)
            if max(x['corrected_residual_us'] for x in future)<=tolerance:
                confirms.append((max(x['corrected_residual_us'] for x in future),c,future))
        if not confirms:continue
        _,c,future=min(confirms,key=lambda x:(x[0],x[1]))
        proposals.append((a,b,c,links,future))
    proposals.sort(key=lambda p:(-len(p[0]),max(x['corrected_residual_us'] for x in p[3]),p[:3]))
    records=[];edge_map={};outgoing={};incoming={}
    for a,b,c,links,future in proposals:
        all_links=links+future
        if any((x['from_event'] in outgoing and outgoing[x['from_event']]!=x['to_event']) or
               (x['to_event'] in incoming and incoming[x['to_event']]!=x['from_event']) for x in all_links):continue
        # Avoid duplicate evidence for exactly the same transition.
        if any(r['source_events']==list(a) and r['destination_events']==list(b) for r in records):continue
        eid=len(records)
        record={'evidence_id':eid,'task_count':len(a),'source_events':list(a),
            'destination_events':list(b),'confirmation_events':list(c),
            'source_order':[events[i]['platforms'] for i in a],
            'destination_order':[events[i]['platforms'] for i in b],
            'confirmation_order':[events[i]['platforms'] for i in c],
            'source_start_s':events[a[0]]['start_s'],'destination_start_s':events[b[0]]['start_s'],
            'confirmation_start_s':events[c[0]]['start_s'],'tolerance_us':tolerance,
            'links':links,'confirmation_links':future}
        records.append(record)
        for kind,rows in [('permutation',links),('confirmation',future)]:
            for x in rows:
                aa=x['from_event'];bb=x['to_event'];outgoing[aa]=bb;incoming[bb]=aa
                value=dict(x,evidence_id=eid,kind=kind,tolerance_us=tolerance)
                key=(aa,bb)
                if key not in edge_map or kind=='permutation':edge_map[key]=value
    audit={'bundle_counts':{str(k):len(v) for k,v in bundles.items()},
        'stable_calibration_residuals':len(stable),'residual_tolerance_us':tolerance,
        'calibration_policy':'5 * p99 stable same-order residual when enough samples; conservative floor otherwise; bounded by fixed floor/cap',
        'confirmed_reorders':len(records),'supported_edges':len(edge_map)}
    return records,edge_map,audit
