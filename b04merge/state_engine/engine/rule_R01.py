# -*- coding: utf-8 -*-
"""Label-blind multi-sensor cadence/template baseline for R01.

Detection functions receive RF, PW, PA, TOA and observation identities.
Truth is opened ONLY by evaluate(), after predictions have been saved.
No learned thresholds or label-based cycle boundaries. Missing-group edges use
same-platform timing and raw-signal checks; missing CPIs never invent pulses.
"""
from pathlib import Path
from itertools import combinations
import argparse,json,time,hashlib
import numpy as np
import pandas as pd
from schedule_reorder_R01 import detect_schedule_reorders
from pulse_group_association_R01 import associate_pulse_groups
from chain_PRI_rules import apply_chain_PRI_rules, pri_value, pri_equal
from platform_chain_continuity import partition_platform_chains, classify_restart, continuous_platform_support
from overlap_chain_routes import resolve_overlaps
from tail_reference_alignment import tail_references
from final_chain_merge import propose_final_merges
from chain_density_threshold import density_chain_check
from bounded_memo import BoundedMemo
from overlap_density_prefilter import filter_overlap_sequences
from scheduling_group_density_prefilter import filter_scheduling_groups
from four_group_overlap_prefilter import filter_four_groups
from pri_waveform_templates import PRI_RANGES_US, template_pri

HERE=Path(__file__).resolve().parent
CHAIN_STAGE_OBSERVER=None

def observe_chain_stage(stage,events,nxt,steps,active,final_pass):
    if CHAIN_STAGE_OBSERVER is not None:
        CHAIN_STAGE_OBSERVER(stage,events,nxt,steps,active,final_pass)

OUT=HERE/'rule_R01_PRI_both_overlap_routes_tail_aligned_continuous_platform_final_merge'
CONFIG={
 'version':53,'class':'R01','period_s':.4,'cadence_tolerance_us':250.,
 'final_same_platform_chain_merge':True,'final_chain_merge_tolerance_s':.1,
 'chain_PRI_short_limit_enabled':True,'chain_PRI_tail_triple_enabled':True,
 'chain_PRI_short_length':10,'chain_PRI_short_max_values':2,
 'chain_PRI_tail_size':2,'chain_PRI_tolerance_us':.001,
 'enforce_platform_reentry_continuity':False,
 'resolve_overlapping_chain_members':True,'enforce_fused_route_continuity':True,
 'pulse_group_first_enabled':True,'pulse_group_adjacency_cpi_fraction':0.25,
 'pulse_group_allow_shared_sensor_members':True,
 'pulse_group_start_tolerance_us':1000.,'pulse_group_max_members':4,
 'pulse_group_phase_tolerance_us':2.,
 'require_overlap_new_chain_confirmation':True,
 'overlap_max_assignments':4096,'overlap_confirmation_rounds':4,
 'platform_member_entry_first':True,
 'amplitude_member_entry_first':False,
 'protect_confirmed_member_routes':False,
 'preserve_member_prefix_order':False,
 'variable_member_routes':False,
 'PA_new_chain_only':True,
 'overlap_min_rounds':2,
 'overlap_platform_first':True,'overlap_RF_distribution_enabled':False,
 'overlap_PA_fallback_enabled':True,'overlap_PA_baseline_groups':1,'overlap_PA_rise_db':10.,
 'pulse_group_policy':'Adjacent CPI members may be observed by the same receiver. Associate maximal groups by start period, then jointly maximize shared-platform member support with a unique one-to-one match. This preserves richer same-platform identity across order and PRI changes. Amplitude is used only to confirm a new chain in overlap hypothesis testing. Preserve uniquely supported same-platform member identities first. Only when multiple equally supported identity maps remain, prefer the original-period timing within that tied set. Amplitude confirms new-chain hypotheses only; never rank member assignments by amplitude similarity. New members start chains; removed members do not cross-connect. Temporary common phase shifts require confirmation.',
 'schedule_reorder_enabled':True,'schedule_bundle_adjacency_us':250.,
 'schedule_frame_query_us':1000.,'schedule_max_tasks':4,
 'schedule_residual_floor_us':2.,'schedule_residual_cap_us':250.,
 'schedule_calibration_min_samples':30,
 'schedule_reorder_policy':'Require complete adjacent CPI bundles, unique same-platform and same-PRI task matching, a permutation explaining every task offset, and the same new order one round later. Protect supported links before ordinary greedy edges. No fabricated pulses or state labels.',
 'prefer_same_platform':True,
 'tail_silence_enabled':True,'tail_silence_window_s':.6,
 'tail_silence_scope':'same_platform',
 'tail_complete_platform_alignment':True,
 'tail_silence_platform_policy':'Check each terminal platform using all its raw pulses. A platform observing every real event of the same fused chain, both consecutive terminal groups, and signals in a fully observed lookahead window supplies a complete-chain reference. Its coarse suffix overrides dropout/future-censor fine suffixes for this chain only.',
 'tail_silence_window':'[last group start + 0.4 s, last group start + 1.0 s). The lookahead window length is 0.6 s.',
 'tail_insufficient_future_policy':'Future observation window cut off by recording horizon: do not impose a two-coarse suffix. Preserve search/coarse prefix counting and otherwise continue fine tracking. Do not claim observed silence.',
 'cadence_tolerance_mode':'first_cpi_half',
 'traffic_window_radius_s':.1,'traffic_sparse_CPI_multiplier':1.5,'traffic_busy_CPI_multiplier':.5,
 'traffic_scope':'Same target and shared platform(s), or source-platform(s) for a cross-platform fallback. Exclude the entire proposed destination group on each checked platform.',
 'traffic_incomplete_context_policy':'Inactive under first_cpi_half: ordinary links do not inspect +/-0.1 s traffic.',
 'constant_half_CPI_policy':'Ordinary links, external search predecessors, and fine missing-group links use 0.5 * source nominal CPI duration regardless of nearby traffic. Independently proven schedule links keep the calibrated corrected-time tolerance.',
 'CPI_duration_policy':'256 * within-group median PRI; fused events prefer complete observations. Partial observed pulse count is not nominal CPI size.',
 'missing_PRI_policy':'Fall back to the original 250 us when a required PRI cannot be estimated.',
 'min_candidate_chain_groups_for_tracking':5,
 'short_chain_count_policy':'Unique observed CPI member groups in the complete sequence, including an external search predecessor when present; virtual missing positions never count.',
 'search_prefix_groups':1,
 'search_head_pw_limit_us':1.,'search_head_pw_policy':'All pulses of the starting search group must have finite positive PW strictly below 1 us. Wide search groups may still exist elsewhere; they cannot anchor a tracking cycle.',
 'require_search_first_tracking_PRI_match':True,'search_PRI_tolerance_us':.001,
 'search_PRI_policy':'Search and first coarse group require matching finite within-group median PRI. Reject mismatched external predecessors; for an unanchored head with mismatched next PRI, detach that head as a search fragment and continue looking forward.',
 'tracking_pw_us':[.7,.8,.9],'pw_tolerance_us':.025,
 'max_pulses_per_CPI':256,'observation_gap_factor':5.,
 'rf_split_jump_MHz':6.,'pw_band_step_us':.4,
 'cross_platform_full_head_tolerance_us':1000.,
 'cross_platform_rf_median_tolerance_MHz':3.,'cross_platform_PRI_tolerance_us':1.,
 'cross_platform_min_overlap_fraction':.5,'coarse_prefix_groups':10,'coarse_suffix_groups':2,
 'minimum_fine_groups':1,'no_skipped_cadence_positions':False,
 'allow_single_missing_group_in_fine':True,
 'max_missing_groups_in_fine':7,'fine_gap_silence_min_missing':3,
 'short_gap_max_observed_groups':1,
 'missing_group_requires_fine_phase':False,
 'fine_gap_scope':'same_instance_same_platform_only',
 'fine_gap_policy':'Same instance and shared observing platform only. Up to 7 missing groups: interval (missing+1)*0.4 s with source half-CPI tolerance. Prefer shorter gaps. Missing 1-2: check the entire open interval (source platform group END, destination platform group START), permitting pulses from at most one observed segmented group, including search and wide-PW groups. Missing 3-7: retain the closed interval [source platform group START+0.4 s, destination platform group START-0.4 s], requiring zero raw pulses. Count unique original segmentation group IDs, not candidates or virtual groups. Missing history rejects unprovable checks. No phase prerequisite; virtual groups never fabricate pulses.',
 'search_predecessor_scope':'same_instance_same_platform_only',
 'head_policy':'Only consider an observed predecessor sharing a platform with the candidate chain head at -0.4 s; otherwise first candidate is search. A scheduling-group member explicitly identified as newly inserted starts its own chain and cannot borrow another member as an external search predecessor. A member with a proven continuation cannot also be borrowed as another chain search head. Save both hypotheses only when feasible.',
 'short_chain_policy':'Fewer than 5 unique observed groups including an external search head: all search. Virtual missing CPI slots do not count toward this threshold. Otherwise one search group, ten coarse, fine, and two coarse tail when the template fits.',
 'file_end_policy':'File end is an observation cutoff, not proof of cycle end. Suppress coarse suffix independently on platforms whose tail lookahead window extends beyond the recording horizon.',
 'state_output_policy':'Only 0=search, 1=coarse tracking, 2=fine tracking are permitted, including strict outputs. Unconfirmed period origins use validated existing-cycle evidence; otherwise search. Conflicting assignments without a unique confident state use search. No unknown state.',
 'scope':'Retrospective exploratory evaluation of already inspected R01 training data; not an unseen test score.',
 'target_id_usage':'Known-instance grouping only; not a classifier feature.'}

def apply_r01_r04_pri_profile():
    """User-requested R01-R04 entry profile; not shared import defaults."""
    CONFIG.pop('PRI_relative_tolerance',None)
    CONFIG.update(PRI_comparison_statistic='median',
        amplitude_member_entry_first=False,protect_confirmed_member_routes=False)
    CONFIG['search_PRI_policy']='Search and first coarse group use within-group median PRI with a 0.001 us absolute tolerance; no state labels determine links.'
    CONFIG['scope'] += ' User-requested profile: within-group median PRI, 0.001 us absolute matching; amplitude-assisted member entry confirmation and confirmed-route protection are disabled.'


def configure():
    global OUT
    original=dict(CONFIG)
    CONFIG['class']='R01';OUT=HERE/'rule_R01_PRI_both_overlap_routes_tail_aligned_continuous_platform_final_merge'
    apply_r01_r04_pri_profile()
    return original


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def csv(path,frame):
    with path.open('w',encoding='utf-8-sig',newline='') as f:frame.to_csv(f,index=False)

def source_observation_end(manifest):
    # Source-wide horizon: an instance stopping early is not the end of the recording.
    return max(float(np.load(str(HERE/'cache'/(e['stem']+'_toa.npy')),mmap_mode='r')[-1])
               for e in manifest['entries'])/1e6

def load_features():
    manifest=json.loads((HERE/'cache/manifest.json').read_text())
    parts={};expected={}
    for e in manifest['entries']:
        stem=e['stem'];c=np.load(str(HERE/'cache'/(stem+'_class.npy')),mmap_mode='r')
        class_id=int(CONFIG['class'][1:])
        if int(c[0])!=class_id:continue
        assert (c==class_id).all()
        # The state arrays are intentionally not opened here.
        p={k:np.load(str(HERE/'cache'/(stem+'_'+k+'.npy'))) for k in ['x','toa','ids']}
        key=(int(e['target_id']),int(e['platform_id']))
        parts.setdefault(key,[]).append(p);expected[key]=expected.get(key,0)+e['n']
    streams={}
    for key,ps in sorted(parts.items()):
        toa=np.concatenate([p['toa'] for p in ps]);ids=np.concatenate([p['ids'] for p in ps])
        x=np.concatenate([p['x'][:,:3] for p in ps]);order=np.lexsort((ids,toa))
        streams[key]={'t':toa[order]/1e6,'ids':ids[order],
                      'rf':np.round(x[order,0].astype(float),1),'pw':np.round(x[order,1].astype(float),1),
                      'pa':np.round(x[order,2].astype(float),1)}
        assert len(ids)==expected[key] and np.all(np.diff(streams[key]['t'])>0)
    return streams,manifest,expected

def group_cpi_fragments(t, rf, bounds, gap_boundaries, cpi_size):
    """Rejoin gap-separated fragments that fit one CPI on an observed PRI grid."""
    spans = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        pri = None
        if spans and start in gap_boundaries:
            previous, _, previous_pri = spans[-1]
            if stop - previous <= cpi_size:
                left = t[previous:start]
                right = t[start:stop]
                reference = left if len(left) >= len(right) else right
                pri = previous_pri if previous_pri is not None else (
                    float(np.median(np.diff(reference))) if len(reference) >= 3 else None)
                template = template_pri(t[previous:stop], CONFIG)
                for trial in dict.fromkeys((template, pri)):
                    if trial is None or not trial > 0:
                        continue
                    positions = (t[previous:stop] - t[previous]) / trial
                    slots = np.rint(positions)
                    if (slots[-1] < cpi_size and np.all(np.diff(slots) > 0)
                            and np.all(abs(positions - slots) <= 0.2 + 1e-9)
                            and abs(np.median(rf[previous:start]) - np.median(rf[start:stop]))
                            <= CONFIG['rf_split_jump_MHz']):
                        spans[-1] = (previous, stop, trial)
                        break
                if spans[-1][1] == stop:
                    continue
        spans.append((start, stop, None))
    return spans


def isolated_rf_jumps(t, rf, band, cpi_size):
    limit = CONFIG['rf_split_jump_MHz']
    edges = set(np.flatnonzero(abs(np.diff(rf)) > limit) + 1)
    limits = CONFIG.get('pri_template_range_us', PRI_RANGES_US.get(CONFIG.get('class')))
    ignored = np.zeros(len(t), dtype=bool)
    inserted = np.zeros(len(t), dtype=bool)
    excursions = ((start, start + length) for start in sorted(edges)
                  for length in (1, 2) if start + length in edges)
    for start, stop in excursions:
        count = stop - start
        if count > 2 or start < 2 or stop + 2 > len(t):
            continue
        before = np.median(rf[start-2:start])
        after = np.median(rf[stop:stop+2])
        if (abs(before - after) > limit
                or np.any(abs(rf[start:stop] - before) <= limit)
                or np.any(abs(rf[start:stop] - after) <= limit)
                or np.any(np.r_[band[start-2:start], band[stop:stop+2]] != band[start-1])
                or ignored[start-2:stop+2].any()):
            continue
        intervals = np.diff(t[start-2:stop+2]) * 1e6
        reference = np.median(intervals[[0, -1]])
        average = (t[stop] - t[start-1]) * 1e6 / (count + 1)
        low, high = limits or (0.9 * reference, 1.1 * reference)
        flank = intervals[[0, -1]]
        flank_slots = np.maximum(1, np.rint(flank / ((low + high) / 2)))
        checked_intervals = np.r_[flank / flank_slots, intervals[1:-1]]
        across = (t[stop] - t[start-1]) * 1e6
        if (low - 1e-6 <= across <= high + 1e-6
                and np.all(intervals[1:-1] > 0)
                and np.all((flank / flank_slots >= 0.8 * low) & (flank / flank_slots <= 1.2 * high))
                and flank_slots.sum() + 2 <= cpi_size):
            ignored[start:stop] = True
            inserted[start:stop] = True
            continue
        if (low - 1e-6 <= average <= high + 1e-6
                and np.all(band[start:stop] == band[start-1])
                and np.all((checked_intervals >= 0.8 * low) & (checked_intervals <= 1.2 * high))
                and flank_slots.sum() + count + 2 <= cpi_size):
            ignored[start:stop] = True
    return edges, ignored, inserted


def segment(s,target,platform):
    t=s['t'];rf=s['rf'];pw=s['pw'];gap=np.r_[np.nan,np.diff(t)*1e6]
    ref=pd.Series(gap).rolling(32,min_periods=4).median().shift(1).values
    valid=np.isfinite(ref)&np.isfinite(gap);large=np.zeros(len(t),bool)
    large[valid]=gap[valid]>CONFIG['observation_gap_factor']*ref[valid]
    cuts=set(np.r_[0,np.flatnonzero(large),len(t)].astype(int).tolist())
    # R01 PW jitters within .7/.8/.9, 1.1/1.2/1.3, or 1.5/1.6/1.7.
    # A pulse-level .1 us change is NOT a CPI boundary.
    band=np.rint(pw/CONFIG['pw_band_step_us']).astype(int)
    cpi_size=int(CONFIG['max_pulses_per_CPI'])
    rf_edges, rf_outliers, rf_insertions = isolated_rf_jumps(t, rf, band, cpi_size)
    clean_rf = rf.copy()
    for start in np.flatnonzero(rf_outliers & ~np.r_[False, rf_outliers[:-1]]):
        stop = start + 1 + int(start + 1 < len(t) and rf_outliers[start + 1])
        clean_rf[start:stop] = rf[start-1]
    waveform_cuts={int(i) for i in np.flatnonzero(np.diff(band)!=0)+1
                   if not (rf_insertions[i-1] or rf_insertions[i])}
    waveform_cuts.update(int(i) for i in rf_edges if not (rf_outliers[i-1] or rf_outliers[i]))
    cuts.update(waveform_cuts)
    coarse=sorted(cuts);bounds=[0];cpi_size=int(CONFIG['max_pulses_per_CPI'])
    assert cpi_size>0
    for a,b in zip(coarse[:-1],coarse[1:]):
        # Waveform/observation boundaries anchor each run independently.
        # The configured nominal CPI size also defines incomplete observations.
        if rf_insertions[a:b].any():
            observed = np.flatnonzero(~rf_insertions[a:b])
            bounds.extend(a + observed[cpi_size::cpi_size])
        else:
            bounds.extend(range(a+cpi_size,b,cpi_size))
        bounds.append(b)
    bounds=np.unique(bounds);index=np.empty(len(t),np.int32);rows=[]
    gap_boundaries = set(np.flatnonzero(large)) - waveform_cuts
    spans = group_cpi_fragments(t, clean_rf, bounds, gap_boundaries, cpi_size)
    for gid,(a,b,grid_pri) in enumerate(spans):
        index[a:b]=gid;ww=pw[a:b][~rf_insertions[a:b]]
        pri_intervals = gap[a+1:b]
        kept = np.flatnonzero(~rf_outliers[a:b])
        if grid_pri is not None or kept.size != b-a:
            times = t[a+kept]
            if grid_pri is None:
                slots = kept - np.cumsum(rf_insertions[a:b])[kept]
            else:
                slots = np.rint((times - t[a]) / grid_pri)
            pri_intervals = np.diff(times) * 1e6 / np.diff(slots)
        narrow=np.min(abs(ww[:,None]-np.array(CONFIG['tracking_pw_us'])[None,:]),axis=1)<=CONFIG['pw_tolerance_us']
        rows.append({'target_id':target,'platform_id':platform,'group_local':gid,'a':int(a),'b':int(b),
          'n':int(b-a-rf_insertions[a:b].sum()),'start_s':float(t[a]),'end_s':float(t[b-1]),
          'rf_median_MHz':float(np.median(clean_rf[a:b][kept])) if kept.size else float(np.median(clean_rf[a:b])),
          'rf_outlier_pulse_indices':tuple(a + int(i) for i in np.flatnonzero(rf_outliers[a:b])),
          'pw_median_us':float(np.median(ww)),
          'PRI_median_us':float(np.median(pri_intervals)) if len(pri_intervals) else np.nan,
          'PRI_mean_us':float(np.mean(pri_intervals)) if len(pri_intervals) else np.nan,
          'pa_mean_dbm':float(np.mean(s['pa'][a:b])) if 'pa' in s else np.nan,
          'pw_max_us':float(np.max(ww)),
          'width_fraction':float(narrow.mean()),'candidate':bool(narrow.mean()>=.95),
          'partial':bool(b-a-rf_insertions[a:b].sum()<cpi_size)})
    return rows,index

def fuse_after_cpi_count_filter(groups, streams, indices):
    from collections import defaultdict
    from run_R08_platform_cpi_trim import supplement_cpis

    native = int(CONFIG['max_pulses_per_CPI'])
    minimum = (native * 45 + 99) // 100
    if not groups:
        return [], np.empty(0, np.int32), []
    initial, original_mapping, initial_matches = fuse(groups)
    needs_review = {original_mapping[i] for i, group in enumerate(groups)
                    if group['n'] < minimum}
    if not needs_review:
        return initial, original_mapping, initial_matches
    observations = defaultdict(lambda: defaultdict(list))
    for platform, stream in streams.items():
        events = original_mapping[indices[platform]]
        mask = np.isin(events, list(needs_review))
        for event, time, pulse, amplitude in zip(
                events[mask], stream['t'][mask], stream['ids'][mask], stream['pa'][mask]):
            observations[event][str(platform)].append((time, pulse, amplitude))
    supplements, _ = supplement_cpis(observations, initial, native, CONFIG)
    kept = [index for index, group in enumerate(groups)
            if group['n'] + len(supplements[str(group['platform_id'])].get(
                original_mapping[index], {})) >= minimum]
    mapping = np.full(len(groups), -1, np.int32)
    if not kept:
        return [], mapping, []
    events, valid_mapping, matches = fuse([groups[index] for index in kept])
    mapping[kept] = valid_mapping
    for event in events:
        event['groups'] = '|'.join(str(kept[int(index)]) for index in event['groups'].split('|'))
    for match in matches:
        match['group_a'] = kept[match['group_a']]
        match['group_b'] = kept[match['group_b']]
    return events, mapping, matches


def fuse(groups):
    n=len(groups);parent=np.arange(n);members={i:{int(groups[i]['platform_id'])} for i in range(n)}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    table=pd.DataFrame(groups);edges=[]
    by={p:h.sort_values('start_s') for p,h in table.groupby('platform_id')}
    for pa,pb in combinations(sorted(by),2):
        a=by[pa];b=by[pb];bt=b.start_s.values;bi=b.index.values
        for ia,r in a.iterrows():
            # R01 CPI occupies <= about 50 ms; search a bounded time neighborhood.
            left=np.searchsorted(bt,r.start_s-.06);right=np.searchsorted(bt,r.end_s+.001,side='right')
            for ib in bi[left:right]:
                q=groups[int(ib)]
                delta=abs(r.start_s-q['start_s']);overlap=min(r.end_s,q['end_s'])-max(r.start_s,q['start_s'])
                duration=min(r.end_s-r.start_s,q['end_s']-q['start_s'])
                partial=bool(r.partial or q['partial'])
                if not (delta<=.001 or (partial and duration>0 and overlap/duration>=.5)):continue
                score=delta
                edges.append((score,int(ia),int(ib),float(r.start_s-q['start_s'])))
    used=[]
    for score,a,b,dt in sorted(edges):
        x=find(a);y=find(b)
        if x==y or members[x]&members[y]:continue
        parent[y]=x;members[x]|=members.pop(y)
        used.append({'group_a':a,'group_b':b,'platform_a':groups[a]['platform_id'],
                     'platform_b':groups[b]['platform_id'],'start_a_minus_b_us':dt*1e6})
    cluster={}
    for i in range(n):cluster.setdefault(find(i),[]).append(i)
    events=[];mapping=np.empty(n,np.int32)
    for eid,ids in enumerate(sorted(cluster.values(),key=lambda ids:min(groups[i]['start_s'] for i in ids))):
        h=[groups[i] for i in ids];mapping[ids]=eid
        pw_reference = min(h, key=lambda row: (not row['candidate'], row['pw_median_us']))
        full=[r for r in h if not r['partial']];anchors=full if full else h
        pris=[r['PRI_median_us'] for r in anchors if np.isfinite(r['PRI_median_us']) and r['PRI_median_us']>0]
        pri=float(np.median(pris)) if pris else np.nan
        events.append({'event_id':eid,'start_s':min(r['start_s'] for r in anchors),'end_s':max(r['end_s'] for r in h),
          'rf_median_MHz':float(np.median([r['rf_median_MHz'] for r in h])),
          'pw_median_us':float(pw_reference['pw_median_us']),
          'pw_max_us':float(pw_reference.get('pw_max_us', pw_reference['pw_median_us'])),
          'PRI_median_us':pri,'PRI_mean_us':float(np.mean([r['PRI_mean_us'] for r in anchors if np.isfinite(r.get('PRI_mean_us',np.nan))])) if any(np.isfinite(r.get('PRI_mean_us',np.nan)) for r in anchors) else np.nan,'nominal_CPI_pulses':CONFIG['max_pulses_per_CPI'],
          'platform_start_s':{str(r['platform_id']):r['start_s'] for r in h},
          'platform_end_s':{str(r['platform_id']):r['end_s'] for r in h},
          'platform_pa_mean_dbm':{str(r['platform_id']):float(r.get('pa_mean_dbm',np.nan)) for r in h},
          'nominal_CPI_duration_us':CONFIG['max_pulses_per_CPI']*pri,
          'candidate':bool(pw_reference['candidate']),'n_platforms':len(h),
          'platforms':'|'.join(str(r['platform_id']) for r in h),'groups':'|'.join(str(i) for i in ids),
          'partial_only':bool(not full)})
    return events,mapping,used

def edge_tolerance_us(a,b,observation_times_by_platform=None,recording_end=None,periods=1):
    mode=CONFIG.get('cadence_tolerance_mode','fixed')
    if mode=='fixed':return float(CONFIG['cadence_tolerance_us'])
    da=float(a.get('nominal_CPI_duration_us',np.nan));db=float(b.get('nominal_CPI_duration_us',np.nan))
    if not np.isfinite(da) or da<=0:return float(CONFIG['cadence_tolerance_us'])
    if mode=='adaptive_local_traffic':return adaptive_tolerance_details(a,b,observation_times_by_platform,recording_end,periods)['tolerance_us']
    if mode=='first_cpi_third':return da/3.
    if mode=='first_cpi_half':return da/2.
    if mode=='first_cpi_full':return da
    if mode=='min_cpi_third':
        return min(da,db)/3. if np.isfinite(db) and db>0 else float(CONFIG['cadence_tolerance_us'])
    raise ValueError('Unknown tolerance mode: '+mode)


def shared_platforms(a,b):
    pa=set(str(a.get('platforms','')).split('|'))-{''}
    pb=set(str(b.get('platforms','')).split('|'))-{''}
    return pa&pb


def search_width_eligible(e):
    limit=CONFIG.get('search_head_pw_limit_us')
    if limit is None:return True
    width=float(e.get('pw_max_us',e.get('pw_median_us',np.nan)))
    return bool(np.isfinite(width) and 0<width<float(limit))


def search_PRI_matches(a,b):
    if not CONFIG.get('require_search_first_tracking_PRI_match',False):return True
    return pri_equal(pri_value(a,CONFIG),pri_value(b,CONFIG),CONFIG,CONFIG['search_PRI_tolerance_us'])


def connection_priority(a,b):
    return -len(shared_platforms(a,b)) if CONFIG.get('prefer_same_platform',False) else 0


def adaptive_tolerance_details(a,b,observation_times_by_platform=None,recording_end=None,periods=1):
    duration=float(a.get('nominal_CPI_duration_us',np.nan))
    checked=shared_platforms(a,b)
    if not checked:checked=set(str(a.get('platforms','')).split('|'))-{''}
    radius=CONFIG.get('traffic_window_radius_s',.1);records=[];other=0;complete=bool(checked)
    for pf in sorted(checked):
        center=float(a.get('platform_start_s',{}).get(pf,a['start_s']))+periods*CONFIG['period_s']
        lo=center-radius;hi=center+radius
        raw=None if observation_times_by_platform is None else observation_times_by_platform.get(pf)
        full=bool(raw is not None and (recording_end is None or hi<=recording_end+1e-9))
        count=-1;excluded=0;rest=-1
        if raw is not None:
            i=int(np.searchsorted(raw,lo,side='left'));j=int(np.searchsorted(raw,hi,side='right'));count=j-i
            if pf in str(b.get('platforms','')).split('|'):
                bs=float(b.get('platform_start_s',{}).get(pf,b['start_s']))
                be=float(b.get('platform_end_s',{}).get(pf,b['end_s']))
                bi=int(np.searchsorted(raw,bs,side='left'));bj=int(np.searchsorted(raw,be,side='right'))
                excluded=max(0,min(j,bj)-max(i,bi))
            rest=count-excluded;other+=rest
        complete=complete and full
        records.append({'platform_id':int(pf),'window_start_s':lo,'window_end_s':hi,
                        'raw_pulses':count,'destination_pulses_excluded':excluded,'other_pulses':rest,'complete_context':full})
    factor=CONFIG.get('traffic_sparse_CPI_multiplier',1.5) if complete and other==0 else CONFIG.get('traffic_busy_CPI_multiplier',.5)
    tolerance=duration*factor if np.isfinite(duration) and duration>0 else float(CONFIG['cadence_tolerance_us'])
    return {'tolerance_us':float(tolerance),'CPI_multiplier':float(factor),'expected_periods':int(periods),
            'expected_interval_s':periods*CONFIG['period_s'],'other_pulses':int(other) if complete else -1,
            'complete_context':bool(complete),'platform_windows':records}


def event_predictions(events,platform,strict=False):
    field='strict_platform_pred_states_json' if strict else 'platform_pred_states_json'
    fallback='strict_pred_state' if strict else 'pred_state'
    return np.array([json.loads(e.get(field,'{}')).get(str(platform),e[fallback]) for e in events],dtype=np.int8)


def decode(events,observation_min,observation_max,observation_times=None,recording_end=None,observation_times_by_platform=None,observation_group_ids_by_platform=None,_final_merge_edges=None):
    if observation_times is not None:
        observation_times=np.asarray(observation_times,dtype=float)
        assert observation_times.ndim==1 and np.isfinite(observation_times).all() and (np.diff(observation_times)>=0).all()
    n=len(events);t=np.array([e['start_s'] for e in events]);cand=np.array([e['candidate'] for e in events])
    # First establish ordinary one-period edges. Fine-only missing-group bridges
    # are tested later, after a label-blind template position is available.
    candidates=np.flatnonzero(cand);ct=t[candidates];edges=[];tol=CONFIG['cadence_tolerance_us']/1e6
    mode=CONFIG.get('cadence_tolerance_mode','fixed')
    durations=[float(e.get('nominal_CPI_duration_us',np.nan)) for e in events]
    valid_durations=[d for d in durations if np.isfinite(d) and d>0]
    divisor=1./CONFIG.get('traffic_sparse_CPI_multiplier',1.5) if mode=='adaptive_local_traffic' else (1. if mode=='first_cpi_full' else (2. if mode=='first_cpi_half' else 3.))
    max_query_tol=tol if mode=='fixed' else max([CONFIG['cadence_tolerance_us']]+[d/divisor for d in valid_durations])/1e6
    details_cache=BoundedMemo(CONFIG['connection_detail_cache_limit']) if CONFIG.get('connection_detail_cache_limit',0)>0 else {}
    def details(a,b,periods=1):
        key=(int(a),int(b),int(periods))
        if key not in details_cache:
            details_cache[key]=adaptive_tolerance_details(events[a],events[b],observation_times_by_platform,recording_end,periods) if mode=='adaptive_local_traffic' else {'tolerance_us':edge_tolerance_us(events[a],events[b]),'CPI_multiplier':.5 if mode=='first_cpi_half' else np.nan,'traffic_check_used':False,'connection_kind':mode,'other_pulses':-1,'complete_context':False,'platform_windows':[],'expected_periods':periods,'expected_interval_s':periods*CONFIG['period_s']}
        return details_cache[key]
    pulse_groups,pulse_transitions,pulse_edges,pulse_control,pulse_audit=associate_pulse_groups(events,CONFIG)
    covered=pulse_control.get('member_to_group',{})
    new_members=pulse_control.get('new_members',set())
    removed_members=pulse_control.get('removed_members',set())
    if CONFIG.get('prefilter_overlap_density_enabled',False):
        prefilter=filter_scheduling_groups if CONFIG.get('density_prefilter_unit')=='scheduling_group' else filter_overlap_sequences
        if CONFIG.get('density_prefilter_unit')=='four_fused_groups':
            rejected,density_audit=filter_four_groups(events,candidates,CONFIG)
        else:
            rejected,density_audit=prefilter(events,candidates,observation_times_by_platform,
                observation_group_ids_by_platform,CONFIG,recording_end)
        for record in density_audit:
            events[record['event_id']]['overlap_density_prefilter']=record
        for i in rejected:cand[i]=False
        candidates=np.flatnonzero(cand);ct=t[candidates]
        pulse_edges={key:value for key,value in pulse_edges.items() if key[0] not in rejected and key[1] not in rejected}
        covered={i:frame for i,frame in covered.items() if i not in rejected}
    observe_chain_stage(6,events,{a:b for a,b in pulse_edges},{key:1 for key in pulse_edges},set(covered),_final_merge_edges is not None)
    for a in candidates:
        lo=np.searchsorted(ct,t[a]+.4-max_query_tol);hi=np.searchsorted(ct,t[a]+.4+max_query_tol,side='right')
        if CONFIG.get('bound_ordinary_query_to_source',False) and mode in ['fixed','first_cpi_half','first_cpi_third','first_cpi_full']:
            query_tol=edge_tolerance_us(events[a],events[a])/1e6
            lo=max(lo,np.searchsorted(ct,np.nextafter(t[a]+.4-query_tol,-np.inf)))
            hi=min(hi,np.searchsorted(ct,np.nextafter(t[a]+.4+query_tol,np.inf),side='right'))
        for b in candidates[lo:hi]:
            if a in removed_members or b in new_members:continue
            if (a in covered or b in covered) and not shared_platforms(events[a],events[b]):continue
            residual=abs(t[b]-t[a]-.4)
            if residual<=details(a,b)['tolerance_us']/1e6:
                edges.append((residual,int(a),int(b)))
    reorder_records,schedule_edges,schedule_audit=detect_schedule_reorders(events,CONFIG)
    schedule_edges={key:value for key,value in schedule_edges.items()
                    if key[0] not in removed_members and key[1] not in new_members and
                    (not CONFIG.get('prefilter_overlap_density_enabled',False) or (cand[key[0]] and cand[key[1]]))}
    schedule_edges.update(pulse_edges)
    # Evidence has a much tighter corrected-time test than ordinary CPI tolerance.
    # Deduplicate ordinary/supported edges so branch diagnostics remain meaningful.
    edge_values={(a,b):residual for residual,a,b in edges}
    for (a,b),proof in schedule_edges.items():
        edge_values[(a,b)]=proof['corrected_residual_us']/1e6
    edges=[(residual,a,b) for (a,b),residual in edge_values.items()]
    def selected_details(a,b,periods=1):
        base=details(a,b,periods)
        proof=schedule_edges.get((a,b)) if periods==1 else None
        if proof is None:return base
        return dict(base,tolerance_us=proof['tolerance_us'],CPI_multiplier=np.nan,
            expected_interval_s=proof['expected_interval_us']/1e6,
            connection_kind='schedule_'+proof['kind'],schedule_evidence_id=proof['evidence_id'],
            schedule_offset_change_us=proof['offset_change_us'],
            proof_type=proof.get('proof_type','permutation'),
            pulse_group_transition_id=proof.get('pulse_group_transition_id',-1),
            acceptance_residual_us=proof.get('acceptance_residual_us',proof['corrected_residual_us']),
            member_residual_is_diagnostic=proof.get('proof_type')=='pulse_group',
            raw_adaptive_tolerance_us=base['tolerance_us'])
    nxt={};prev={};branch={}
    for residual,a,b in edges:branch[a]=branch.get(a,0)+1
    ordered_edges=sorted(edges,key=lambda x:((x[1],x[2]) not in pulse_edges,(x[1],x[2]) not in schedule_edges,connection_priority(events[x[1]],events[x[2]]),x[0],x[1],x[2]))
    for residual,a,b in ordered_edges:
        if a not in nxt and b not in prev:nxt[a]=b;prev[b]=a
    steps={(a,b):1 for a,b in nxt.items()};bridge_records=[]
    observe_chain_stage(7,events,nxt,steps,set(candidates),_final_merge_edges is not None)
    def path_from_head(head):
        path=[int(head)]
        while path[-1] in nxt:path.append(nxt[path[-1]])
        return path
    overlap_records,overlap_proofs=resolve_overlaps(events,pulse_groups,nxt,prev,steps,CONFIG,
        observation_times_by_platform,observation_group_ids_by_platform)
    schedule_edges.update(overlap_proofs);pulse_edges.update(overlap_proofs)
    for (a,b),proof in overlap_proofs.items():
        periods=int(proof.get('periods',1))
        if nxt.get(a)!=b or periods<2:continue
        for k in range(1,periods):
            bridge_records.append(dict(from_event=a,to_event=b,virtual_start_s=float(t[a]+k*CONFIG['period_s']),
                phase='unassigned',virtual_state=None,virtual_offset=k,missing_groups_on_edge=periods-1,
                gap_silence_check=proof.get('gap_checks',[])))
    for row in overlap_records:
        if not row['selected']:continue
        plan=row['best_plan']
        for a,b in plan['links']:
            new_members.discard(b);removed_members.discard(a)
        new_members.update(row.get('confirmed_new_heads',[]))
        for head in row.get('continuing_heads',[]):new_members.discard(head)
        if plan['hypothesis']=='successive_overlap':new_members.add(plan['new_members'][0])
        if plan['hypothesis']=='successive_overlap' and not row.get('window_open',False):removed_members.add(plan['old_members'][-1])
    observe_chain_stage(8,events,nxt,steps,set(candidates),_final_merge_edges is not None)
    def search_predecessors(chain):
        first=chain[0]
        if first in new_members:return []
        lo=np.searchsorted(t,t[first]-.4-max_query_tol);hi=np.searchsorted(t,t[first]-.4+max_query_tol,side='right')
        pp=[i for i in range(lo,hi) if i not in chain and search_width_eligible(events[i]) and shared_platforms(events[i],events[first]) and search_PRI_matches(events[i],events[first]) and abs(t[first]-t[i]-.4)<=details(i,first)['tolerance_us']/1e6]
        # A proven continuing member cannot also serve as another task's search head.
        pp=[i for i in pp if not (i in nxt and nxt[i]!=first and (i,nxt[i]) in pulse_edges)]
        pp.sort(key=lambda i:(connection_priority(events[i],events[first]),abs(t[first]-t[i]-.4),i))
        return pp
    pri_head_cuts=[];width_head_cuts=[]
    if CONFIG.get('require_search_first_tracking_PRI_match',False):
        # Only validate the search-to-first-coarse boundary. Later tracking PRI
        # may change and must not be constrained by this head rule.
        for initial in candidates:
            if initial in prev:continue
            head=int(initial)
            while head in nxt:
                chain=path_from_head(head)
                if search_predecessors(chain) or (search_width_eligible(events[head]) and search_PRI_matches(events[head],events[nxt[head]])):break
                following=nxt.pop(head);prev.pop(following);steps.pop((head,following))
                if not search_width_eligible(events[head]):width_head_cuts.append((head,following))
                if not search_PRI_matches(events[head],events[following]):pri_head_cuts.append((head,following))
                head=following
    if CONFIG.get('allow_single_missing_group_in_fine',False):
        proposed=[];bridge_periods={};bridge_silence={}
        max_missing=int(CONFIG.get('max_missing_groups_in_fine',1))
        def gap_silence(a,b,missing):
            short=missing<int(CONFIG.get('fine_gap_silence_min_missing',3))
            group_limit=CONFIG.get('short_gap_max_observed_groups') if short else None
            if short and group_limit is None:
                return {'required':False,'passed':True,'platform_windows':[]}
            checks=[]
            for pf in sorted(shared_platforms(events[a],events[b])):
                if short:
                    lo=float(events[a].get('platform_end_s',{}).get(pf,events[a]['end_s']))
                    hi=float(events[b].get('platform_start_s',{}).get(pf,t[b]))
                else:
                    lo=float(events[a].get('platform_start_s',{}).get(pf,t[a]))+.4
                    hi=float(events[b].get('platform_start_s',{}).get(pf,t[b]))-.4
                raw=None if observation_times_by_platform is None else observation_times_by_platform.get(pf)
                ii=0 if raw is None else int(np.searchsorted(raw,lo+1e-9 if short else lo-1e-9,side='right' if short else 'left'))
                jj=0 if raw is None else max(ii,int(np.searchsorted(raw,hi-1e-9 if short else hi+1e-9,side='left' if short else 'right')))
                count=-1 if raw is None else jj-ii
                ids=None if observation_group_ids_by_platform is None else observation_group_ids_by_platform.get(pf)
                observed_ids=[] if count==0 else (np.unique(ids[ii:jj]).astype(int).tolist() if ids is not None and count>0 else None)
                group_count=len(observed_ids) if observed_ids is not None else -1
                passed=(group_count>=0 and group_count<=int(group_limit)) if short else count==0
                checks.append({'platform_id':pf,'window_start_s':lo,'window_end_s':hi,
                               'raw_pulses':count,'observed_group_count':group_count,'observed_group_ids':observed_ids,
                               'max_observed_groups':int(group_limit) if short else 0,
                               'passed':passed,'closed_interval':not short,
                               'window_scope':'entire_between_groups' if short else 'trim_0.4s_each_side'})
            return {'required':True,'kind':'at_most_one_observed_group' if short else 'no_raw_pulses',
                    'passed':bool(checks) and all(c['passed'] for c in checks),'platform_windows':checks}
        for a in candidates:
            if a in nxt:continue
            for missing in range(1,max_missing+1):
                periods=missing+1;interval=periods*CONFIG['period_s']
                lo=np.searchsorted(ct,t[a]+interval-max_query_tol);hi=np.searchsorted(ct,t[a]+interval+max_query_tol,side='right')
                for b in candidates[lo:hi]:
                    if b in prev or not shared_platforms(events[a],events[b]):continue
                    residual=abs(t[b]-t[a]-interval)
                    if residual>details(a,b,periods)['tolerance_us']/1e6:continue
                    check=gap_silence(a,b,missing)
                    if not check['passed']:continue
                    proposed.append((residual,int(a),int(b)));bridge_periods[(a,b)]=periods;bridge_silence[(a,b)]=check
        proposed.sort(key=lambda x:(bridge_periods[(x[1],x[2])],connection_priority(events[x[1]],events[x[2]]),x[0],x[1],x[2]))
        continuations={}
        for option in proposed:continuations.setdefault(option[1],[]).append(option)
        changed=True
        while changed:
            changed=False
            for residual,a,b in proposed:
                if a in nxt or b in prev:continue
                head=a
                while head in prev:head=prev[head]
                left=path_from_head(head);right=path_from_head(b)
                offset=1 if search_predecessors(left) else 0
                source_slot=offset+sum(steps[(i,j)] for i,j in zip(left[:-1],left[1:]))
                destination_slot=source_slot+bridge_periods[(a,b)]
                last_slot=destination_slot+sum(steps[(i,j)] for i,j in zip(right[:-1],right[1:]))
                first_fine=CONFIG.get('search_prefix_groups',1)+CONFIG['coarse_prefix_groups']
                # Plan consecutive missing-group gaps together when needed:
                # all endpoints must be fine before committing any bridge.
                require_fine=CONFIG.get('missing_group_requires_fine_phase',True)
                if require_fine and source_slot<first_fine:continue
                plan=[(a,b,source_slot,destination_slot)];planned=set(left+right);supported=True
                while require_fine and destination_slot>last_slot-2:
                    tail=right[-1]
                    options=[x for x in continuations.get(tail,[]) if x[2] not in prev and x[2] not in planned]
                    if not options:supported=False;break
                    _,aa,bb=options[0];ss=last_slot;dd=ss+bridge_periods[(aa,bb)]
                    right=path_from_head(bb);planned.update(right);plan.append((aa,bb,ss,dd))
                    destination_slot=dd;last_slot=dd+sum(steps[(i,j)] for i,j in zip(right[:-1],right[1:]))
                if not supported:continue
                for aa,bb,ss,dd in plan:
                    periods=bridge_periods[(aa,bb)]
                    nxt[aa]=bb;prev[bb]=aa;steps[(aa,bb)]=periods
                    for k in range(1,periods):
                        bridge_records.append({'from_event':aa,'to_event':bb,'virtual_start_s':float(t[aa]+k*.4),
                          'phase':'unassigned','virtual_state':None,'source_slot_at_join':ss,
                          'virtual_offset':k,'missing_groups_on_edge':periods-1,
                          'gap_silence_check':bridge_silence[(aa,bb)],
                          'virtual_slot_at_join':ss+k,'destination_slot_at_join':dd})
                changed=True
    observe_chain_stage(9,events,nxt,steps,set(candidates),_final_merge_edges is not None)
    fused_return_cuts=[];protected_returns=[]
    if CONFIG.get('enforce_fused_route_continuity',False):
        # Receiver constraints cut a fused route, never just one receiver's
        # state for the same CPI. Overlap routes have already been resolved.
        for head in [a for a in candidates if a not in prev]:
            sequence=path_from_head(head);slots={sequence[0]:0};expected=[0.]
            for aa,bb in zip(sequence[:-1],sequence[1:]):
                periods=steps.get((aa,bb),1);slots[bb]=slots[aa]+periods
                expected.append(expected[-1]+selected_details(aa,bb,periods).get('expected_interval_s',periods*.4))
            _,breaks=partition_platform_chains(sequence,slots,events,CONFIG,
                observation_times_by_platform,observation_group_ids_by_platform,
                lambda a,b:expected[b]-expected[a],
                lambda a,b,k:edge_tolerance_us(events[a],events[b],observation_times_by_platform,recording_end,k))
            for row in breaks:
                support=continuous_platform_support(sequence,slots,events,row['from_event'],row['to_event'],row['platform_id'])
                if support:
                    protected_returns.append(dict(row,continuous_reference_platforms=support))
                    continue
                dest=row['to_event'];src=prev.pop(dest,None)
                if src is not None:
                    nxt.pop(src,None);steps.pop((src,dest),None)
                    new_members.add(dest);fused_return_cuts.append(dict(row,cut_from_event=src))
    if _final_merge_edges:
        for row in _final_merge_edges:
            a=row['from_event'];b=row['to_event']
            old=nxt.pop(a,None)
            if old is not None:prev.pop(old,None);steps.pop((a,old),None)
            old=prev.pop(b,None)
            if old is not None:nxt.pop(old,None);steps.pop((old,b),None)
            nxt[a]=b;prev[b]=a;steps[(a,b)]=1
            new_members.discard(b);removed_members.discard(a)
            schedule_edges[(a,b)]=dict(tolerance_us=row['tolerance_s']*1e6,expected_interval_us=CONFIG['period_s']*1e6,
                corrected_residual_us=row['residual_s']*1e6,offset_change_us=0.,evidence_id=-1,kind='final_chain_merge')
    # A fragment inside an overlap cannot become a fresh cycle merely because
    # local member matching left it without a predecessor.
    overlap_context=set();confirmed_overlap_heads=set();unconfirmed_member_heads=set()
    if CONFIG.get('require_overlap_new_chain_confirmation',False):
        for row in overlap_records:
            confirmed_overlap_heads.update(row.get('confirmed_new_heads',[]))
            unconfirmed_member_heads.update(row.get('unconfirmed_origin_heads',[]))
            for fid in row.get('guard_groups',row['overlap_groups'])+([row['right_group']] if row['right_group']>=0 else []):
                overlap_context.update(pulse_groups[fid]['members'])
            if row['selected'] and row['best_plan']['hypothesis']=='successive_overlap':
                confirmed_overlap_heads.add(row['best_plan']['new_members'][0])
    chains=[path_from_head(a) for a in candidates if a not in prev]
    pred=np.zeros(n,dtype=np.int8);strict=pred.copy();cycle_id=np.full(n,-1,np.int32)
    cycles=[];assignments={};strict_assignments={};platform_assignments={};strict_platform_assignments={}
    pri_guard_records=[];pri_forced_search=set()
    platform_parts=[];platform_breaks=[];platform_overrides={}
    inherited_positions={};position_origin={}
    saved_predecessors=[search_predecessors(chain) for chain in chains]
    platform_scope=CONFIG.get('tail_silence_scope')=='same_platform'
    def assign(e,label,cid,confident,overrides=None,feature_forced_search=False):
        overrides={} if overrides is None else overrides
        if feature_forced_search:label=0;confident=True;overrides={}
        labels=[]
        for pf in str(events[e].get('platforms','')).split('|'):
            if not pf:continue
            value=overrides.get(pf,label);labels.append(value)
            platform_assignments.setdefault((e,pf),[]).append((value,cid))
            if confident:strict_platform_assignments.setdefault((e,pf),[]).append((value,cid))
        canonical=labels[0] if labels and len(set(labels))==1 else label
        assignments.setdefault(e,[]).append((canonical,cid))
        if confident:strict_assignments.setdefault(e,[]).append((canonical,cid))
    for original_chain_index,original_chain in enumerate(chains):
        chain=list(original_chain)
        first=chain[0];last=chain[-1]
        origin_unconfirmed=first in unconfirmed_member_heads and first not in confirmed_overlap_heads
        overlap_reset_blocked=first in overlap_context and first not in confirmed_overlap_heads
        predecessors=[] if overlap_reset_blocked else saved_predecessors[original_chain_index]
        a_ok=search_width_eligible(events[chain[0]]) and (len(chain)<2 or search_PRI_matches(events[chain[0]],events[chain[1]]));b_ok=bool(predecessors)
        cid=len(cycles);external=predecessors[0] if b_ok else None
        sequence=([external]+chain) if b_ok else chain
        pri_rejected=False
        if CONFIG.get('chain_PRI_short_limit_enabled',False) or CONFIG.get('chain_PRI_tail_triple_enabled',False):
            guard=apply_chain_PRI_rules(sequence,events,CONFIG)
            pri_guard_records.append(dict(guard,source_chain_index=original_chain_index,
                                           original_events=list(sequence),proposed_cycle_id=cid))
            removed=guard['removed'];pri_forced_search.update(removed)
            for eid in removed:
                dest=nxt.pop(eid,None)
                if dest is not None:prev.pop(dest,None);steps.pop((eid,dest),None)
                src=prev.pop(eid,None)
                if src is not None:nxt.pop(src,None);steps.pop((src,eid),None)
            sequence=guard['retained']
            if not sequence:continue
            pri_rejected=guard['rejected']
            if pri_rejected:pri_forced_search.update(sequence)
            chain=[eid for eid in sequence if eid!=external]
            first=chain[0];last=chain[-1]
        prefix_count=CONFIG.get('search_prefix_groups',1)
        inheritance=None
        if overlap_reset_blocked:
            references=[]
            for row in overlap_records:
                scope=row.get('guard_groups',row['overlap_groups'])+([row['right_group']] if row['right_group']>=0 else [])
                if not any(first in pulse_groups[fid]['members'] for fid in scope):continue
                anchor=pulse_groups[row['left_group']]['members'][0]
                if anchor not in inherited_positions or t[anchor]>=t[first]:continue
                if origin_unconfirmed:
                    duration=float(events[anchor].get('nominal_CPI_duration_us',np.nan))
                    limit=duration*.5/1e6 if np.isfinite(duration) else .00025
                    if not shared_platforms(events[anchor],events[first]) or abs(t[first]-t[anchor]-CONFIG['period_s'])>limit:continue
                if not pri_equal(pri_value(events[anchor],CONFIG),pri_value(events[first],CONFIG),CONFIG):continue
                origin=position_origin[anchor]
                if not origin['tracking_eligible']:continue
                references.append((connection_priority(events[anchor],events[first]),-t[anchor],anchor,origin))
            if not origin_unconfirmed and (not references or all(r[0]==0 for r in references)):
                # A receiver may join an already observed task inside the
                # overlap. Its phase can come from another established fused
                # route one period earlier, even if the singleton boundary
                # itself was only a search candidate.
                expected=t[first]-CONFIG['period_s']
                for anchor,position in inherited_positions.items():
                    if t[anchor]>=t[first] or abs(t[anchor]-expected)>max_query_tol:continue
                    origin=position_origin[anchor]
                    if not origin['tracking_eligible']:continue
                    if not pri_equal(pri_value(events[anchor],CONFIG),pri_value(events[first],CONFIG),CONFIG):continue
                    references.append((connection_priority(events[anchor],events[first]),abs(t[anchor]-expected),anchor,origin))
            if references:
                _,_,anchor,origin=min(references,key=lambda r:r[:3])
                offset=inherited_positions[anchor]+max(1,int(round((t[first]-t[anchor])/CONFIG['period_s'])))
                inheritance=dict(anchor_event=anchor,position=offset,origin=origin,
                    same_platform=bool(shared_platforms(events[anchor],events[first])))
        if inheritance is None:
            searches=sequence[:prefix_count];tracking=sequence[prefix_count:];search=searches[0]
            slots={sequence[0]:0}
        else:
            searches=[];tracking=list(sequence);search=inheritance['origin']['search_event']
            slots={sequence[0]:inheritance['position']}
        for aa,bb in zip(sequence[:-1],sequence[1:]):slots[bb]=slots[aa]+steps.get((aa,bb),1)
        last_slot=slots[last];tracking_slots=max(0,last_slot-prefix_count+1)
        virtuals=[dict(r,virtual_slot=slots[r['from_event']]+r.get('virtual_offset',1)) for r in bridge_records if r['from_event'] in chain and r['to_event'] in chain]
        left_censored=bool(t[search]-.4<observation_min-tol and events[search]['partial_only'])
        right_censored=bool(t[last]+.4>observation_max+tol)
        ambiguous=bool(a_ok and b_ok)
        branched=any(branch.get(i,0)>1 for i in chain)
        observed_chain_groups=len(set(sequence))
        force_search=observed_chain_groups<CONFIG['min_candidate_chain_groups_for_tracking'] or pri_rejected
        density_checks=[]
        if CONFIG.get('adaptive_min_chain_enabled',False):
            short,density_checks=density_chain_check(sequence,events,observation_times_by_platform,
                observation_group_ids_by_platform,CONFIG,observation_max if recording_end is None else recording_end)
            force_search=short or pri_rejected
        # Length/density/PRI rejection establishes search independently of the
        # physical period origin. Lack of overlap authorization alone does not.
        feature_forced_search=bool(force_search)
        force_search=force_search or (overlap_reset_blocked and inheritance is None)
        origin=(inheritance['origin'] if inheritance is not None else
                dict(cycle_id=cid,search_event=search,tracking_eligible=not force_search))
        for eid in sequence:
            inherited_positions[eid]=slots[eid];position_origin[eid]=origin
            events[eid]['period_origin_unconfirmed']=origin_unconfirmed
            events[eid]['cycle_origin_id']=origin['cycle_id']
            events[eid]['position_from_cycle_origin']=slots[eid]
        full_template=tracking_slots>=13 and not force_search
        window_start=float(t[last]+CONFIG['period_s'])
        window_end=window_start+CONFIG.get('tail_silence_window_s',5.)
        horizon=float(observation_max if recording_end is None else recording_end)
        full_window=bool(observation_times is not None and window_end<=horizon+1e-9)
        signals_in_window=-1;next_signal=np.nan
        if observation_times is not None:
            ii=int(np.searchsorted(observation_times,window_start,side='left'))
            jj=int(np.searchsorted(observation_times,window_end,side='left'))
            signals_in_window=jj-ii
            if ii<len(observation_times):next_signal=float(observation_times[ii])
        silent=bool(CONFIG.get('tail_silence_enabled',False) and full_window and signals_in_window==0)
        platform_checks=[];silent_platforms=set()
        if platform_scope:
            terminal_platforms=set()
            if full_template:
                for eid in tracking[-2:]:terminal_platforms.update(str(events[eid].get('platforms','')).split('|'))
            terminal_platforms.discard('')
            for pf in sorted(terminal_platforms):
                last_for_pf=next(eid for eid in reversed(sequence) if pf in str(events[eid].get('platforms','')).split('|'))
                anchor=float(events[last_for_pf].get('platform_start_s',{}).get(pf,t[last_for_pf]))
                ws=anchor+CONFIG['period_s'];we=ws+CONFIG.get('tail_silence_window_s',5.)
                raw=None if observation_times_by_platform is None else observation_times_by_platform.get(pf)
                wf=bool(raw is not None and we<=horizon+1e-9);cnt=-1;ns=np.nan
                if raw is not None:
                    i=int(np.searchsorted(raw,ws,side='left'));j=int(np.searchsorted(raw,we,side='left'));cnt=j-i
                    if i<len(raw):ns=float(raw[i])
                quiet=bool(CONFIG.get('tail_silence_enabled',False) and wf and cnt==0)
                if quiet:silent_platforms.add(pf)
                platform_checks.append({'platform_id':int(pf),'anchor_event_id':int(last_for_pf),'anchor_start_s':anchor,
                    'window_start_s':ws,'window_end_s':we,'window_seconds':CONFIG.get('tail_silence_window_s',5.),
                    'full_window':wf,'signals':cnt,'next_signal_s':ns,'silent':quiet,
                    'silent_5s':quiet and CONFIG.get('tail_silence_window_s',5.)==5.,
                    'silent_2s':quiet and CONFIG.get('tail_silence_window_s',5.)==2.})
                platform_checks[-1]['silent_0_6s']=quiet and CONFIG.get('tail_silence_window_s',5.)==.6
                platform_checks[-1]['silent_1_6s']=quiet and CONFIG.get('tail_silence_window_s',5.)==1.6
            silent=bool(silent_platforms)
        future_censored_platforms={str(c['platform_id']) for c in platform_checks if c['window_end_s']>horizon+1e-9}
        tail_exempt_platforms=silent_platforms|future_censored_platforms
        references=tail_references(sequence,events,slots,platform_checks,
            platform_scope and full_template and CONFIG.get('tail_complete_platform_alignment',False))
        aligned_platforms=set(tail_exempt_platforms) if references else set()
        if references:tail_exempt_platforms=set()
        all_terminal_exempt=bool(platform_checks) and all(str(c['platform_id']) in tail_exempt_platforms for c in platform_checks)
        apply_tail_coarse=full_template and not (all_terminal_exempt if platform_scope else (silent or window_end>horizon+1e-9))
        confident=force_search or not (ambiguous or left_censored or right_censored or branched or not full_template)
        for virtual in virtuals:
            slot=virtual['virtual_slot']
            state=0 if force_search or slot<prefix_count else (1 if slot-prefix_count<10 or (apply_tail_coarse and slot>=last_slot-1) else 2)
            virtual.update(virtual_state=state,phase=['search','coarse_tracking','fine_tracking'][state])
        fine_virtuals=[v for v in virtuals if v['virtual_state']==2]
        for eid in searches:assign(eid,0,cid,confident,feature_forced_search=feature_forced_search)
        for eid in tracking:
            k=slots[eid]-prefix_count
            if force_search:state=0
            elif k<10:state=1
            elif apply_tail_coarse and slots[eid]>=last_slot-1:state=1
            else:state=2
            overrides={pf:2 for pf in tail_exempt_platforms} if platform_scope and full_template and slots[eid]>=last_slot-1 else None
            assign(eid,state,cid,confident,overrides,feature_forced_search=feature_forced_search)
        cycles.append({'cycle_id':cid,'search_event':search,'search_events':'|'.join(str(i) for i in searches),
          'search_head_pw_eligible':search_width_eligible(events[search]),
          'search_head_pw_max_us':events[search].get('pw_max_us',events[search].get('pw_median_us',np.nan)),
          'search_first_tracking_PRI_match':search_PRI_matches(events[search],events[tracking[0]]) if tracking else False,
          'search_PRI_us':events[search].get('PRI_median_us',np.nan),
          'first_tracking_PRI_us':events[tracking[0]].get('PRI_median_us',np.nan) if tracking else np.nan,
          'search_groups_observed':len(searches),'search_groups_requested':prefix_count,
          'first_tracking_event':tracking[0] if tracking else -1,
          'last_event':last,'start_s':float(t[search]),'last_start_s':float(t[last]),'last_end_s':events[last]['end_s'],
          'tracking_groups':len(tracking),'tracking_slots':tracking_slots,'cycle_total_slots':last_slot+1,
          'fine_groups_nominal':0 if force_search else max(0,tracking_slots-(12 if apply_tail_coarse else 10)),
          'positions_from_search_json':json.dumps(slots),'virtual_fine_groups':len(fine_virtuals),
          'virtual_fine_groups_json':json.dumps(fine_virtuals),
          'virtual_missing_groups':len(virtuals),'virtual_missing_groups_json':json.dumps(virtuals),
          'candidate_chain_groups':len(chain),'observed_chain_groups':observed_chain_groups,
          'external_search_groups_counted':int(external is not None),
          'forced_search_short_chain':force_search,
          'feature_forced_search':feature_forced_search,
          'unconfirmed_origin_forced_search':bool(origin_unconfirmed and force_search),
          'minimum_chain_density_checks_json':json.dumps(density_checks),
          'forced_search_PRI_limit':pri_rejected,
          'short_fragment':not full_template,'two_coarse_tail_applied':apply_tail_coarse,
          'tail_window_start_s':window_start,'tail_window_end_s':window_end,
          'tail_window_fully_observed':full_window,'signals_in_tail_window':signals_in_window,
          'next_observed_signal_s':next_signal,'tail_silence':silent,'tail_silence_seconds':CONFIG.get('tail_silence_window_s',5.),
          'tail_silence_5s':silent and CONFIG.get('tail_silence_window_s',5.)==5.,
          'tail_silence_2s':silent and CONFIG.get('tail_silence_window_s',5.)==2.,
          'tail_silence_0_6s':silent and CONFIG.get('tail_silence_window_s',5.)==.6,
          'tail_silence_1_6s':silent and CONFIG.get('tail_silence_window_s',5.)==1.6,
          'tail_scope':CONFIG.get('tail_silence_scope','all_platforms'),
          'tail_reference_platforms':'|'.join(references),
          'tail_aligned_platforms':'|'.join(sorted(aligned_platforms)),
          'tail_complete_platform_alignment_applied':bool(aligned_platforms),
          'tail_platform_checks_json':json.dumps(platform_checks,allow_nan=True),
          'tail_silent_platforms':'|'.join(sorted(silent_platforms)),
          'tail_future_unobserved_platforms':'|'.join(sorted(future_censored_platforms)),
          'tail_future_unobserved':bool(future_censored_platforms) if platform_scope else window_end>horizon+1e-9,
          'tail_two_changed_to_fine':bool(full_template and (tail_exempt_platforms if platform_scope else silent)),
          'file_end_treated_as_cycle_end':False,
          'period_origin_unconfirmed':origin_unconfirmed,
          'overlap_reset_blocked':overlap_reset_blocked,
          'period_count_inherited':inheritance is not None,
          'cycle_origin_id':origin['cycle_id'],
          'inheritance_anchor_event':inheritance['anchor_event'] if inheritance else -1,
          'inheritance_same_platform':inheritance['same_platform'] if inheritance else False,
          'inherited_first_position':slots[sequence[0]],
          'observed_fragment_start_s':float(t[first]),
          'overlap_new_chain_confirmed':first in confirmed_overlap_heads,
          'hypothesis':'B_external_search' if b_ok else 'A_head_is_search',
          'A_feasible':a_ok,'B_feasible':b_ok,'head_ambiguous':ambiguous,
          'left_censored':left_censored,'right_censored':right_censored,'branched':branched,
          'strict_accepted':confident,'merged_platforms':len(set(p for i in chain for p in events[i]['platforms'].split('|'))),
          'event_ids':'|'.join(str(i) for i in sequence)})
        cycles[-1]['search_predecessor_rule_json']=json.dumps(details(external,first)) if external is not None else '{}'
        for eid in sequence:
            for pf in str(events[eid]['platforms']).split('|'):
                if pf:
                    events[eid].setdefault('platform_chain_ids',{})[pf]=cid
                    events[eid].setdefault('platform_chain_positions',{})[pf]=slots[eid]
        if CONFIG.get('enforce_platform_reentry_continuity',False):
            expected_prefix=[0.]
            for aa,bb in zip(sequence[:-1],sequence[1:]):
                periods=steps.get((aa,bb),1)
                expected_prefix.append(expected_prefix[-1]+selected_details(aa,bb,periods).get('expected_interval_s',periods*.4))
            parts,breaks=partition_platform_chains(sequence,slots,events,CONFIG,
                observation_times_by_platform,observation_group_ids_by_platform,
                lambda a,b:expected_prefix[b]-expected_prefix[a],
                lambda a,b,k:edge_tolerance_us(events[a],events[b],observation_times_by_platform,horizon,k))
            platform_breaks.extend(dict(r,cycle_id=cid) for r in breaks)
            for part in parts:
                pf=part['platform_id'];ids=part['events'];part_id=len(platform_parts)
                positions={eid:slots[eid] for eid in ids}
                info={}
                if part['restart']:
                    raw=None if observation_times_by_platform is None else observation_times_by_platform.get(pf)
                    info=classify_restart(ids,slots,events,pf,CONFIG,raw,horizon,force_search)
                    positions=info['positions']
                    for eid,value in info['labels'].items():
                        platform_overrides[(eid,pf)]=(value,cid,info['strict_accepted'])
                for eid in ids:
                    events[eid].setdefault('platform_chain_ids',{})[pf]=part_id
                    events[eid].setdefault('platform_chain_positions',{})[pf]=positions[eid]
                platform_parts.append(dict(part,platform_chain_id=part_id,cycle_id=cid,
                    positions=positions,reclassification=info))
    observe_chain_stage(10,events,nxt,steps,set(candidates)-pri_forced_search,_final_merge_edges is not None)
    for (eid,pf),(value,cid,confident) in platform_overrides.items():
        if eid in pri_forced_search:continue
        platform_assignments[(eid,pf)]=[(value,cid)]
        strict_platform_assignments[(eid,pf)]=[(value,cid)]
    for eid in pri_forced_search:
        old=assignments.get(eid,[]);cid=old[0][1] if old else -1
        assignments[eid]=[(0,cid)];strict_assignments[eid]=[(0,cid)]
        for pf in str(events[eid].get('platforms','')).split('|'):
            if pf:
                platform_assignments[(eid,pf)]=[(0,cid)];strict_platform_assignments[(eid,pf)]=[(0,cid)]
    conflicts=0
    for eid,aa in assignments.items():
        labels=set(a[0] for a in aa)
        if len(labels)==1:pred[eid]=aa[0][0];cycle_id[eid]=aa[0][1]
        else:
            confident_labels={value for value,cid in strict_assignments.get(eid,[])}
            pred[eid]=next(iter(confident_labels)) if len(confident_labels)==1 else 0
            conflicts+=1
    strict=pred.copy()
    for eid,aa in strict_assignments.items():
        labels=set(a[0] for a in aa)
        strict[eid]=aa[0][0] if len(labels)==1 else pred[eid]
    for i,e in enumerate(events):
        b=nxt.get(i,-1)
        pp={};sp={}
        for pf in str(e.get('platforms','')).split('|'):
            if not pf:continue
            aa=platform_assignments.get((i,pf),[]);labels=set(x[0] for x in aa)
            pp[pf]=int(aa[0][0]) if len(labels)==1 else (0 if aa else int(pred[i]))
            aa=strict_platform_assignments.get((i,pf),[]);labels=set(x[0] for x in aa)
            sp[pf]=int(aa[0][0]) if len(labels)==1 else pp[pf]
        e.update({'pred_state':int(pred[i]),'strict_pred_state':int(strict[i]),'cycle_id':int(cycle_id[i]),
                  'assigned_cycle_states_json':json.dumps([{'state':int(v),'cycle_id':int(c)} for v,c in assignments.get(i,[])]),
                  'platform_pred_states_json':json.dumps(pp),'strict_platform_pred_states_json':json.dumps(sp),
                  'platform_chain_ids_json':json.dumps(e.pop('platform_chain_ids',{})),
                  'platform_chain_positions_json':json.dumps(e.pop('platform_chain_positions',{})),
                  'platform_predictions_differ':len(set(pp.values()))>1,
                  'next_event_id':int(b),'next_periods':steps[(i,b)] if b>=0 else 0,
                  'next_missing_groups':steps[(i,b)]-1 if b>=0 else 0,
                  'next_expected_interval_s':selected_details(i,b,steps[(i,b)]).get('expected_interval_s',steps[(i,b)]*.4) if b>=0 else np.nan,
                  'next_residual_us':float(abs(t[b]-t[i]-selected_details(i,b,steps[(i,b)]).get('expected_interval_s',steps[(i,b)]*.4))*1e6) if b>=0 else np.nan,
                  'next_raw_residual_us':float(abs(t[b]-t[i]-steps[(i,b)]*.4)*1e6) if b>=0 else np.nan,
                  'next_schedule_supported':(i,b) in schedule_edges if b>=0 else False,
                  'pulse_group_id':covered.get(i,-1),
                  'pulse_group_new_member':i in new_members,
                  'pulse_group_removed_member':i in removed_members,
                  'next_pulse_group_supported':(i,b) in pulse_edges if b>=0 else False,
                  'next_pulse_group_transition_id':pulse_edges[(i,b)]['pulse_group_transition_id'] if (i,b) in pulse_edges else -1,
                  'next_acceptance_residual_us':schedule_edges[(i,b)].get('acceptance_residual_us',schedule_edges[(i,b)]['corrected_residual_us']) if (i,b) in schedule_edges else (float(abs(t[b]-t[i]-steps[(i,b)]*.4)*1e6) if b>=0 else np.nan),
                  'next_schedule_offset_us':schedule_edges[(i,b)]['offset_change_us'] if (i,b) in schedule_edges else 0.,
                  'next_schedule_evidence_id':schedule_edges[(i,b)]['evidence_id'] if (i,b) in schedule_edges else -1,
                  'next_connection_kind':('schedule_'+schedule_edges[(i,b)]['kind']) if (i,b) in schedule_edges else ('fine_gap' if b>=0 and steps[(i,b)]>1 else ('ordinary' if b>=0 else 'none')),
                  'next_gap_silence_json':json.dumps(bridge_silence.get((i,b),{})) if CONFIG.get('allow_single_missing_group_in_fine',False) else '{}',
                  'next_tolerance_us':selected_details(i,b,steps[(i,b)])['tolerance_us'] if b>=0 else np.nan,
                  'next_CPI_multiplier':selected_details(i,b,steps[(i,b)])['CPI_multiplier'] if b>=0 else np.nan,
                  'next_other_pulses':details(i,b,steps[(i,b)])['other_pulses'] if b>=0 else -1,
                  'next_traffic_rule_json':json.dumps(selected_details(i,b,steps[(i,b)])) if b>=0 else '{}',
                  'next_same_platform':bool(shared_platforms(e,events[b])) if b>=0 else False,
                  'next_shared_platforms':'|'.join(sorted(shared_platforms(e,events[b]))) if b>=0 else '',
                  'candidate_successor_count':branch.get(i,0)})
    if CONFIG.get('final_same_platform_chain_merge',False) and _final_merge_edges is None:
        merges=propose_final_merges([[int(i) for i in c['event_ids'].split('|')] for c in cycles],events,
            CONFIG['period_s'],CONFIG['final_chain_merge_tolerance_s'])
        if merges:
            result=decode(events,observation_min,observation_max,observation_times,recording_end,
                observation_times_by_platform,observation_group_ids_by_platform,merges)
            result[-1]['final_chain_merges']=merges
            return result
    return pred,strict,cycle_id,cycles,{'chains':len(chains),'candidate_events':int(cand.sum()),'conflicting_events':conflicts,
        'final_chain_merges':_final_merge_edges or [],
        'cadence_edges':len(nxt),'same_platform_edges':sum(bool(shared_platforms(events[a],events[b])) for a,b in nxt.items()),
        'cross_platform_edges':sum(not bool(shared_platforms(events[a],events[b])) for a,b in nxt.items()),
        'tail_silence_changed_cycles':sum(c['tail_two_changed_to_fine'] for c in cycles),
        'recording_end_s':horizon if len(cycles) else float(observation_max if recording_end is None else recording_end),
        'search_width_invalid_head_edges_removed':len(width_head_cuts),
        'search_PRI_mismatch_head_edges_removed':len(pri_head_cuts),
        'fine_missing_group_bridges':len(set((r['from_event'],r['to_event']) for r in bridge_records)),
        'chain_PRI_guard_records':pri_guard_records,
        'overlap_reset_blocked_cycles':sum(bool(c.get('overlap_reset_blocked')) for c in cycles),
        'overlap_route_records':overlap_records,'fused_return_cut_records':fused_return_cuts,
        'continuous_platform_protected_returns':protected_returns,
        'platform_chain_records':platform_parts,'platform_chain_break_records':platform_breaks,
        'chain_PRI_forced_search_events':len(pri_forced_search),
        'virtual_missing_groups':len(bridge_records),
        'fine_virtual_missing_groups':sum(c['virtual_fine_groups'] for c in cycles),
        'schedule_reorder_detection':schedule_audit,
        'schedule_reorder_evidence':reorder_records,
        'schedule_supported_selected_edges':sum((a,b) in schedule_edges for a,b in nxt.items()),
        'pulse_group_association':pulse_audit,
        'pulse_group_records':pulse_groups,
        'pulse_group_transition_records':pulse_transitions,
        'pulse_group_selected_member_edges':sum((a,b) in pulse_edges for a,b in nxt.items()),
        'max_edge_error_us':float(max([abs(t[b]-t[a]-steps[(a,b)]*.4)*1e6 for a,b in nxt.items()]+[0]))}

def predict():
    started=time.time();OUT.mkdir(exist_ok=True);dump(OUT/'config.json',CONFIG)
    streams,manifest,expected=load_features();audit=[];all_cycles=[];all_events=[];all_groups=[];all_matches=[];all_reorders=[];all_pulse_groups=[];all_pulse_transitions=[];all_pulse_links=[];source_ids=[]
    recording_end=source_observation_end(manifest)
    all_platform_chains=[];all_platform_breaks=[];all_overlap_routes=[];all_fused_cuts=[]
    for target in sorted(set(k[0] for k in streams)):
        groups=[];indices={};global_group={};local={k:s for k,s in streams.items() if k[0]==target}
        for key,s in local.items():
            rows,index=segment(s,*key);offset=len(groups);groups.extend(rows);indices[key]=index+offset
        events,mapping,matches=fuse(groups)
        observed=np.sort(np.concatenate([s['t'] for s in local.values()]))
        by_platform={str(k[1]):s['t'] for k,s in local.items()}
        by_platform_groups={str(k[1]):indices[k] for k in local}
        pred,strict,cycle_index,cycles,stats=decode(events,min(s['t'][0] for s in local.values()),max(s['t'][-1] for s in local.values()),observed,recording_end,by_platform,by_platform_groups)
        for field,dest in [('platform_chain_records',all_platform_chains),('platform_chain_break_records',all_platform_breaks),
                           ('overlap_route_records',all_overlap_routes),('fused_return_cut_records',all_fused_cuts)]:
            for record in stats.pop(field):
                row=dict(record,target_id=target)
                for name in list(row):
                    if isinstance(row[name],(list,dict)):row[name+'_json']=json.dumps(row.pop(name))
                dest.append(row)
        for record in stats.pop('pulse_group_records'):
            row=dict(record,target_id=target)
            for field in ['members','member_platforms','offsets_us']:row[field+'_json']=json.dumps(row.pop(field))
            all_pulse_groups.append(row)
        for record in stats.pop('pulse_group_transition_records'):
            row=dict(record,target_id=target)
            for link in record['links']:
                value=dict(link,target_id=target,transition_id=record['transition_id'],kind=record['kind'])
                value['selected_for_state_chain']=events[link['from_event']]['next_event_id']==link['to_event']
                all_pulse_links.append(value)
            for field in ['source_members','destination_members','source_platforms','destination_platforms','added_members','removed_members','links']:
                row[field+'_json']=json.dumps(row.pop(field))
            all_pulse_transitions.append(row)
        for record in stats.pop('schedule_reorder_evidence'):
            row=dict(record,target_id=target)
            for field in ['source_events','destination_events','confirmation_events','source_order','destination_order','confirmation_order','links','confirmation_links']:
                row[field+'_json']=json.dumps(row.pop(field))
            all_reorders.append(row)
        for key,s in local.items():
            eid=mapping[indices[key]];p=event_predictions(events,key[1])[eid];sp=event_predictions(events,key[1],True)[eid];cid=cycle_index[eid]
            platform_chain=np.array([json.loads(e['platform_chain_ids_json']).get(str(key[1]),-1) for e in events],dtype=np.int32)
            platform_position=np.array([json.loads(e['platform_chain_positions_json']).get(str(key[1]),-1) for e in events],dtype=np.int32)
            assert len(p)==expected[key] and np.isin(p,[0,1,2]).all() and np.isin(sp,[0,1,2]).all()
            stem=CONFIG['class']+'_instance_%d_platform_%d'%key
            ticks=np.rint(s['t']*1e9).astype(np.int64);delta=np.r_[np.nan,np.diff(ticks)/1000.]
            np.savez(str(OUT/(stem+'_predictions.npz')),pulse_id=s['ids'],toa_s=s['t'],rf_mhz=s['rf'],pw_us=s['pw'],pa_dbm=s['pa'],delta_toa_us=delta,
                     event_id=eid,cycle_id=cid,pred_state=p,strict_pred_state=sp,
                     platform_chain_id=platform_chain[eid],platform_chain_position=platform_position[eid])
            source_ids.append(s['ids'])
        for rows in [events,cycles,matches]:
            for r in rows:r['target_id']=target
        for i,g in enumerate(groups):
            value=json.loads(events[mapping[i]]['platform_pred_states_json']).get(str(g['platform_id']),int(pred[mapping[i]]))
            g.update({'group_id':i,'event_id':int(mapping[i]),'pred_state':int(value)})
        all_cycles+=cycles;all_events+=events;all_groups+=groups;all_matches+=matches
        audit.append(dict(target_id=target,rows=sum(len(s['t']) for s in local.values()),groups=len(groups),events=len(events),
                          merged_duplicate_group_observations=len(groups)-len(events),cycles=len(cycles),**stats))
        print('PREDICTED',target,audit[-1],flush=True)
    ids=np.concatenate(source_ids);assert len(np.unique(ids))==len(ids)
    csv(OUT/'platform_chains.csv',pd.DataFrame(all_platform_chains))
    csv(OUT/'platform_chain_breaks.csv',pd.DataFrame(all_platform_breaks))
    csv(OUT/'overlap_routes.csv',pd.DataFrame(all_overlap_routes))
    csv(OUT/'fused_route_cuts.csv',pd.DataFrame(all_fused_cuts))
    for name,rows in [('cycles',all_cycles),('events',all_events),('observed_groups',all_groups),('cross_platform_matches',all_matches)]:csv(OUT/(name+'.csv'),pd.DataFrame(rows))
    csv(OUT/'schedule_reorders.csv',pd.DataFrame(all_reorders,columns=['target_id','evidence_id','task_count','source_start_s','destination_start_s','confirmation_start_s','tolerance_us']+[k+'_json' for k in ['source_events','destination_events','confirmation_events','source_order','destination_order','confirmation_order','links','confirmation_links']]))
    csv(OUT/'pulse_groups.csv',pd.DataFrame(all_pulse_groups))
    csv(OUT/'pulse_group_transitions.csv',pd.DataFrame(all_pulse_transitions))
    csv(OUT/'pulse_group_member_connections.csv',pd.DataFrame(all_pulse_links))
    dump(OUT/'prediction_audit.json',{'status':'PASS','rows':len(ids),'unique_ids':True,'source_counts_match':True,
      'truth_arrays_opened_during_prediction':False,'instance_isolation':True,
      'no_missing_group_edges':not any(x['fine_missing_group_bridges'] for x in audit),
          'fine_missing_group_bridges_enabled':CONFIG.get('allow_single_missing_group_in_fine',False),
          'max_missing_groups_in_fine':CONFIG.get('max_missing_groups_in_fine',1),
          'missing_group_requires_fine_phase':CONFIG.get('missing_group_requires_fine_phase',True),
          'config_sha256':hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest(),'targets':audit,'seconds':time.time()-started})

def metric(y,p):
    # Unknown is a fourth prediction column and counts as an error in all-record accuracy/F1.
    cm=np.zeros((3,4),np.int64)
    np.add.at(cm,(y,np.where(p<0,3,p)),1)
    tp=np.diag(cm[:,:3]).astype(float);support=cm.sum(1);predicted=cm[:,:3].sum(0)
    precision=tp/np.maximum(predicted,1);recall=tp/np.maximum(support,1)
    f1=2*tp/np.maximum(support+predicted,1);known=p>=0
    return {'rows':len(y),'coverage':float(known.mean()),'all_record_accuracy_unknown_is_error':float(tp.sum()/len(y)),
      'covered_accuracy':float((y[known]==p[known]).mean()) if known.any() else None,
      'macro_f1_unknown_is_error':float(f1.mean()),'precision':precision.tolist(),'recall':recall.tolist(),
      'f1':f1.tolist(),'support':support.tolist(),'confusion_true_012_pred_012unknown':cm.tolist()}

def evaluate():
    manifest=json.loads((HERE/'cache/manifest.json').read_text());truth={}
    for e in manifest['entries']:
        c=np.load(str(HERE/'cache'/(e['stem']+'_class.npy')),mmap_mode='r')
        if int(c[0])!=int(CONFIG['class'][1:]):continue
        key=(int(e['target_id']),int(e['platform_id']))
        truth.setdefault(key,[]).append((np.load(str(HERE/'cache'/(e['stem']+'_ids.npy'))),np.load(str(HERE/'cache'/(e['stem']+'_y.npy')))))
    records=[];ys=[];ps=[];ss=[];examples=[];group_audit=[]
    with (OUT/'observed_groups.csv').open(encoding='utf-8-sig') as f:groups=pd.read_csv(f)
    for key,parts in sorted(truth.items()):
        stem=CONFIG['class']+'_instance_%d_platform_%d'%key;a=np.load(str(OUT/(stem+'_predictions.npz')))
        ids=np.concatenate([p[0] for p in parts]);labels=np.concatenate([p[1] for p in parts]);order=np.argsort(ids)
        positions=np.searchsorted(ids[order],a['pulse_id']);assert np.array_equal(ids[order][positions],a['pulse_id'])
        y=labels[order][positions];p=a['pred_state'];sp=a['strict_pred_state']
        frame=pd.DataFrame({k:a[k] for k in a.files});frame['true_state']=y
        frame['target_id']=key[0];frame['platform_id']=key[1]
        frame['error']=p!=y;frame['unknown']=p<0
        csv(OUT/(stem+'_comparison.csv'),frame)
        scores=metric(y,p);strict_scores=metric(y,sp)
        records.append(dict(target_id=key[0],platform_id=key[1],rows=len(y),coverage=scores['coverage'],
          accuracy=scores['all_record_accuracy_unknown_is_error'],covered_accuracy=scores['covered_accuracy'],
          macro_f1=scores['macro_f1_unknown_is_error'],search_f1=scores['f1'][0],coarse_f1=scores['f1'][1],fine_f1=scores['f1'][2],
          strict_coverage=strict_scores['coverage'],strict_accuracy=strict_scores['covered_accuracy']))
        for _,r in groups[(groups.target_id==key[0])&(groups.platform_id==key[1])].iterrows():
            yy=y[int(r.a):int(r.b)];counts=np.bincount(yy,minlength=3)
            group_audit.append({'target_id':key[0],'platform_id':key[1],'group_id':int(r.group_id),
               'true_majority':int(counts.argmax()),'true_purity':float(counts.max()/len(yy))})
        ys.append(y);ps.append(p);ss.append(sp)
        print('EVALUATED',key,'coverage',round(scores['coverage'],4),'macroF1',round(scores['macro_f1_unknown_is_error'],4),flush=True)
    y=np.concatenate(ys);p=np.concatenate(ps);s=np.concatenate(ss)
    result={'scope':CONFIG['scope'],'nominal':metric(y,p),'strict':metric(y,s),'groups':records,
      'note':'Nominal resolves competing head hypotheses by the frozen priority rule. Strict accepts only unambiguous, uncensored cycles. Unknown is not search.'}
    dump(OUT/'metrics.json',result);csv(OUT/'metrics_by_platform.csv',pd.DataFrame(records));csv(OUT/'group_truth_audit.csv',pd.DataFrame(group_audit))
    print('OVERALL',json.dumps(result['nominal']),flush=True)
    # Data/config may now be reviewed; thresholds are not tuned from these scores.
    try:
        cycles=pd.read_csv((OUT/'cycles.csv').open(encoding='utf-8-sig'))
    except pd.errors.EmptyDataError:
        cycles=pd.DataFrame(columns=['target_id','left_censored'])
    selected=[]
    for target,h in cycles.groupby('target_id'):
        h=h[~h.left_censored.astype(bool)]
        if len(h):
            r=h.sort_values(['strict_accepted','tracking_groups'],ascending=[False,False]).iloc[0]
            selected.append({'target_id':int(target),'cycle_id':int(r.cycle_id),'start_s':float(r.start_s),
                             'zoom_start_s':max(0,float(r.start_s)-.2),'zoom_end_s':min(500.1,float(r.start_s)+6.4)})
    csv(OUT/'plot_examples.csv',pd.DataFrame(selected,columns=['target_id','cycle_id','start_s','zoom_start_s','zoom_end_s']))
    html='<!doctype html><meta charset="utf-8"><title>R01 周期规则识别</title><style>body{font-family:Microsoft YaHei,sans-serif;margin:30px;line-height:1.7}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}</style>'
    html+='<h1>R01 跨平台周期规则识别</h1><p>回顾性规则基线；真实标签只在预测保存后用于评估。未知值为 -1，不作为搜索。参数事先固定，没有根据本次得分调参。已知实例分组是前提。</p>'
    html+='<p>名义预测覆盖率 %.2f%%；全部记录准确率 %.2f%%；Macro-F1 %.4f；粗跟踪 F1 %.4f；精跟踪 F1 %.4f。</p>'%(100*result['nominal']['coverage'],100*result['nominal']['all_record_accuracy_unknown_is_error'],result['nominal']['macro_f1_unknown_is_error'],result['nominal']['f1'][1],result['nominal']['f1'][2])
    html+='<p>严格预测仅接受无起点歧义、无头尾截断的周期。覆盖率 %.2f%%；覆盖部分准确率 %s。名义预测的起点优先级是一项假设，不能当作由观测唯一确定的结果。</p>'%(100*result['strict']['coverage'],str(result['strict']['covered_accuracy']))
    html+=pd.DataFrame(records).to_html(index=False)
    html+='<p>文件：<a href="cycles.csv">周期及边界歧义</a> · <a href="events.csv">融合事件</a> · <a href="cross_platform_matches.csv">跨平台关联</a> · <a href="metrics.json">完整指标与混淆矩阵</a> · <a href="config.json">固定规则参数</a></p>'
    html+='<p>MATLAB 运行 plot_R01_rule_predictions 生成四平台真值/预测对照、逐平台载频对照及周期起点放大图。脚本不调用 Python 绘图。</p>'
    (OUT/'report.html').write_text(html.replace('R01',CONFIG['class']),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['predict','evaluate','all'],default='all');args=parser.parse_args()
    configure()
    if args.stage in ['predict','all']:
        original_load=np.load
        def guarded_load(path,*a,**kw):
            if str(path).endswith('_y.npy'):raise AssertionError('Truth requested during inference')
            return original_load(path,*a,**kw)
        try:
            np.load=guarded_load;predict()
        finally:np.load=original_load
        dump(OUT/'transfer_audit.json',dict(destination_class='R01',source_version=CONFIG['version'],
            truth_load_guard_passed=True,allowed_states=[0,1,2],PRI_comparison_statistic='median',
            PRI_relative_tolerance=None,amplitude_member_entry_first=False,protect_confirmed_member_routes=False))
    if args.stage in ['evaluate','all']:evaluate()

if __name__=='__main__':main()
