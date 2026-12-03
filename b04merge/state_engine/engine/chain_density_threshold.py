"""Minimum observed-chain length from per-receiver local group density."""
import numpy as np

def density_chain_check(sequence,events,raw_by_platform,ids_by_platform,config,horizon):
    center=(events[sequence[0]]['start_s']+events[sequence[-1]]['start_s'])/2
    half=float(config.get('min_chain_density_window_s',2.))/2
    lo=max(0.,center-half);hi=min(float(horizon),center+half);checks=[]
    platforms=sorted({p for i in sequence for p in events[i]['platforms'].split('|') if p})
    for pf in platforms:
        observed=sum(pf in events[i]['platforms'].split('|') for i in sequence)
        raw=None if raw_by_platform is None else raw_by_platform.get(pf)
        ids=None if ids_by_platform is None else ids_by_platform.get(pf)
        density=None;groups=None;threshold=int(config['min_candidate_chain_groups_for_tracking'])
        if raw is not None and ids is not None and hi>lo:
            a=int(np.searchsorted(raw,lo));b=int(np.searchsorted(raw,hi))
            groups=len(np.unique(ids[a:b]));density=groups/(hi-lo)
            low,high=config.get('min_chain_density_boundaries',[5.,15.])
            sparse,normal,dense=config.get('min_chain_density_lengths',[3,5,10])
            threshold=int(sparse if density<=low else normal if density<=high else dense)
        checks.append(dict(platform_id=pf,window_start_s=lo,window_end_s=hi,
            local_observed_groups=groups,groups_per_second=density,minimum_chain_groups=threshold,
            observed_chain_groups=observed,accepted=observed>=threshold))
    return not any(c['accepted'] for c in checks),checks
