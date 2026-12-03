import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import rule_R01 as engine
import rule_R08 as entry
from four_group_overlap_prefilter import filter_four_groups
from cpi_start_alignment import align_cpi_starts
from pri_waveform_templates import configure_pri_template, compare_measured_pri
from run_R08_platform_cpi_trim import run as trim_platforms, read_rows
from run_R08_merge_platform_chains import run as merge
from run_R08_tail_predictions import run as predict

job = Path(sys.argv[2])
task = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
cls=task['target_class']
out=job/('object_%02d_%s'%(task['object_id'],cls))
out.mkdir()
if cls == 'R08':
    entry.configure()
else:
    engine.CONFIG.update(task['config'])
engine.CONFIG['pulse_group_max_members'] = None
profiles = json.loads((root.parent / 'profiles.json').read_text(encoding='utf-8'))
engine.CONFIG.pop('pulse_group_adjacency_us', None)
engine.CONFIG['pulse_group_adjacency_cpi_fraction'] = profiles[cls]['pulse_group_adjacency_cpi_fraction']
configure_pri_template(engine.CONFIG, cls)
native = int(engine.CONFIG['max_pulses_per_CPI'])
(out/'config.json').write_text(json.dumps(engine.CONFIG,indent=2,default=str),encoding='utf-8')
obj = task['object_id']
streams = {}
groups = []
indices = {}
for item in task['streams']:
    platform = int(item['platform_id'])
    with np.load(item['path']) as data:
        stream = {key: data[key] for key in data.files}
    streams[platform] = stream
    rows, index = engine.segment(stream, obj, platform)
    indices[platform] = index + len(groups)
    groups.extend(rows)
events, mapping, _ = engine.fuse_after_cpi_count_filter(groups, streams, indices)
print(cls,len(groups),'groups',len(events),'fused events',flush=True)
start_alignment = align_cpi_starts(events, groups, mapping, streams, engine.CONFIG)
candidates = [idx for idx, event in enumerate(events) if event['candidate']]
_, records = filter_four_groups(events, candidates, engine.CONFIG)
def write(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
discarded_groups = np.flatnonzero(mapping < 0)
pulse_event_ids = mapping.copy()
pulse_event_ids[discarded_groups] = -discarded_groups - 2
write(out/'discarded_cpis.csv', ['event_id','platform_id','start_s','end_s','tracking_candidate'],
      ((pulse_event_ids[i], groups[i]['platform_id'], groups[i]['start_s'], groups[i]['end_s'],
        int(groups[i]['candidate'])) for i in discarded_groups))
write(out/'rf_outlier_pulses.csv', ['platform_id','pulse_id','toa_s','rf_mhz'],
      ((g['platform_id'], streams[g['platform_id']]['ids'][i],
        streams[g['platform_id']]['t'][i], streams[g['platform_id']]['rf'][i])
       for g in groups for i in g['rf_outlier_pulse_indices']))
write(out/'pri_template_audit.csv',
      ['platform_id','start_s','measured_PRI_us','nearest_template_us','comparison'],
      ((g['platform_id'], g['start_s'], g['PRI_median_us'],
        *compare_measured_pri(g['PRI_median_us'], engine.CONFIG)) for g in groups))
write(out/'cpi_start_alignment.csv', ['event_id','platform_id','observed_start_s','inferred_start_s','leading_missing_slots'],
      start_alignment)
write(out/'events.csv', ['event_id','start_s','end_s','PRI_median_us','observed_start_s'],
      ((idx,e['start_s'],e['end_s'],e['PRI_median_us'],e.get('observed_start_s',e['start_s'])) for idx,e in enumerate(events)))
fields=['scheduling_group_id','start_s','end_s','member_CPI_count','accepted','event_id']
write(out/'scheduling_groups.csv',fields,([r[k] for k in fields] for r in records))
groups_by_id = {row['scheduling_group_id']: row for row in records}
fields=['candidate_end_s','candidate_start_s','scheduling_group_id','shared_end_s','shared_start_s','supporting_groups']
write(out/'candidate_starts.csv',fields,
      ([r['candidate_end_s'],r['candidate_start_s'],g,r['shared_end_s'],r['shared_start_s'],r['supporting_groups']]
       for g,x in groups_by_id.items() for r in x['supported_intervals']))
for platform, stream in streams.items():
    write(out/('R08_instance_%d_platform_%d_comparison.csv'%(obj,platform)),
          ['event_id','pulse_id','toa_s','pa_dbm'],
          zip(pulse_event_ids[indices[platform]],stream['ids'],stream['t'],stream['pa']))
results=out/'latest_state_pipeline'
trim_platforms(out,results,native,2 if cls=='R08' else 1)
merge(out,results)
predict(out,results)
ids=[]; states=[]; platforms=[]
for platform, stream in sorted(streams.items()):
    by_event={int(row['event_id']):int(row['target_state'])
              for row in read_rows(results/('platform_%d_predictions.csv'%platform))}
    pred=np.fromiter((by_event.get(int(event),0) for event in pulse_event_ids[indices[platform]]),np.int8)
    assert np.isin(pred,[0,1,2]).all()
    ids.append(stream['ids']); states.append(pred); platforms.append(np.full(len(pred),platform,np.int32))
np.savez(out/'predictions.npz',pulse_id=np.concatenate(ids),pred_state=np.concatenate(states),
         strict_pred_state=np.concatenate(states),platform_id=np.concatenate(platforms))
print(cls,'finished',len(np.concatenate(ids)),flush=True)






