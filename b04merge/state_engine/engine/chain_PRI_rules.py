"""Optional label-blind chain validation and right-tail trimming."""
import numpy as np

def pri_value(event,config):
    key='PRI_mean_us' if config.get('PRI_comparison_statistic')=='mean' else 'PRI_median_us'
    return float(event.get(key,event.get('PRI_median_us',np.nan)))

def pri_equal(a,b,config,absolute=.001):
    if not(np.isfinite(a) and np.isfinite(b) and a>0 and b>0):return False
    relative=config.get('PRI_relative_tolerance')
    limit=float(relative)*(a+b)/2 if relative is not None else absolute
    return bool(abs(a-b)<=limit+1e-12)

def distinct_PRI_count(values,tolerance_us=.001,config=None):
    values=sorted(float(x) for x in values if np.isfinite(x) and x>0)
    anchors=[]
    for x in values:
        if not anchors or not pri_equal(x,anchors[-1],config or {},tolerance_us):anchors.append(x)
    return len(anchors)

def apply_chain_PRI_rules(sequence,events,config):
    original=list(sequence);retained=list(sequence);removed=[]
    tol=float(config.get('chain_PRI_tolerance_us',.001))
    def pris(ids):return [pri_value(events[i],config) for i in ids]
    if config.get('chain_PRI_tail_triple_enabled',False):
        size=int(config.get('chain_PRI_tail_size',2))
        while len(retained)>=size:
            x=np.asarray(pris(retained[-size:]),float)
            if np.isfinite(x).all() and (x>0).all() and pri_equal(x.min(),x.max(),config,tol):break
            retained.pop()
        if len(retained)<size:retained=[]
        removed=original[len(retained):]
    unique=distinct_PRI_count(pris(retained),tol,config)
    rejected=bool(config.get('chain_PRI_short_limit_enabled',False) and
                  len(retained)<int(config.get('chain_PRI_short_length',10)) and
                  unique>int(config.get('chain_PRI_short_max_values',2)))
    return dict(retained=retained,removed=removed,rejected=rejected,
                original_groups=len(original),retained_groups=len(retained),
                original_PRI_values=distinct_PRI_count(pris(original),tol,config),retained_PRI_values=unique,
                order='trim_tail_then_check_short_chain',tolerance_us=tol)
