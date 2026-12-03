"""Last-resort evidence using within-receiver amplitude only."""
import numpy as np

def amplitude_rise(events,history,new_head,config):
    threshold=float(config.get('overlap_PA_rise_db',10.))
    checks=[]
    for pf,current in events[new_head].get('platform_pa_mean_dbm',{}).items():
        previous=[float(events[i].get('platform_pa_mean_dbm',{}).get(pf,np.nan)) for i in history]
        previous=[x for x in previous if np.isfinite(x)]
        if not previous or not np.isfinite(current):continue
        baseline=previous[-1];delta=float(current-baseline)
        checks.append(dict(platform_id=pf,baseline_dbm=baseline,current_dbm=float(current),rise_db=delta,passed=delta>=threshold))
    # Each receiver is compared to its own preceding observation. Disagreement
    # between receivers cannot be used to force a fused route change.
    passed=[c['passed'] for c in checks]
    return dict(triggered=bool(passed) and all(passed),checks=checks,new_head=new_head,
                platform_conflict=any(passed) and not all(passed))
