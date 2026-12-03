"""Filter entire adjacent-CPI bundles; density and lengths both count bundles."""
import numpy as np
from overlap_density_prefilter import filter_overlap_sequences


def adjacency_tolerance_us(previous, fraction, reference_pulses=None):
    duration = previous['nominal_CPI_duration_us']
    if reference_pulses is not None:
        duration = reference_pulses * previous['PRI_median_us']
    return duration * fraction


def adjacent_cpis(previous, current, fraction, reference_pulses=None):
    if max(previous['start_s'], current['start_s']) < min(previous['end_s'], current['end_s']):
        return True
    duration = previous['nominal_CPI_duration_us']
    residual = (current['start_s'] - previous['start_s']) * 1e6 - duration
    return (duration > 0 and np.isfinite(residual)
            and abs(residual) <= adjacency_tolerance_us(previous, fraction, reference_pulses) + 1e-6)


def adjacent_cpi_bundles(events, adjacency_fraction=0.25, reference_pulses=None):
    sequences=[];current=[]
    for i,event in enumerate(events):
        fits=False
        if current:
            previous=events[current[-1]]
            fits=adjacent_cpis(previous, event, adjacency_fraction, reference_pulses)
        if current and not fits:sequences.append(current);current=[]
        current.append(i)
    if current:sequences.append(current)
    return sequences


def filter_scheduling_groups(events,candidates,raw_by_platform,ids_by_platform,config,horizon):
    if not events:return set(),[]
    assert len({e['platforms'] for e in events})==1,'Run the bundle prefilter independently per receiver'
    sequences=adjacent_cpi_bundles(events,float(config.get('pulse_group_adjacency_cpi_fraction',0.25)),
        config.get('pulse_group_adjacency_reference_pulses'))
    mapping=np.empty(len(events),dtype=np.int32);bundles=[]
    for bundle_id,members in enumerate(sequences):
        mapping[members]=bundle_id
        bundles.append(dict(start_s=events[members[0]]['start_s'],
            end_s=max(events[i]['end_s'] for i in members),platforms=events[members[0]]['platforms']))
    bundle_ids={pf:mapping[np.asarray(ids,dtype=int)] for pf,ids in ids_by_platform.items()}
    rejected_bundles,audit=filter_overlap_sequences(bundles,np.arange(len(bundles)),raw_by_platform,bundle_ids,config,horizon)
    candidates=set(map(int,candidates));rejected={i for i in candidates if int(mapping[i]) in rejected_bundles}
    records=[]
    for i,event in enumerate(events):
        bundle_id=int(mapping[i]);record=dict(audit[bundle_id])
        record.update(event_id=i,scheduling_group_id=bundle_id,member_CPI_count=len(sequences[bundle_id]),
            candidate_CPI_count=sum(j in candidates for j in sequences[bundle_id]),
            member_event_ids=sequences[bundle_id],CPI_start_s=event['start_s'],CPI_end_s=event['end_s'],
            original_candidate=i in candidates,filter_unit='scheduling_group')
        records.append(record)
    return rejected,records
