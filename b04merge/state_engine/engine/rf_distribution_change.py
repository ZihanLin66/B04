"""Label-blind RF distribution evidence around an overlap block."""
import numpy as np

def rf_change(events,before,after,config):
    def values(ids):
        x=np.array([events[i].get('rf_median_MHz',np.nan) for i in ids],float)
        return x[np.isfinite(x)]
    a=values(before);b=values(after);minimum=int(config.get('overlap_RF_min_groups',8))
    result=dict(changed=False,before_events=list(before),after_events=list(after),before_count=len(a),after_count=len(b))
    if config.get('overlap_RF_mode')=='new_frequency':
        nb=int(config.get('overlap_RF_before_groups',10));na=int(config.get('overlap_RF_after_groups',5))
        result['mode']='new_frequency'
        if len(a)<nb or len(b)<na:
            result['insufficient_window']=True
            return result
        width=float(config.get('overlap_RF_bin_MHz',10.))
        pre=set(np.rint(a/width).astype(np.int64));post=set(np.rint(b/width).astype(np.int64))
        novel=sorted(post-pre)
        result.update(changed=bool(novel),before_frequencies_MHz=[float(x*width) for x in sorted(pre)],
                      after_frequencies_MHz=[float(x*width) for x in sorted(post)],
                      new_frequencies_MHz=[float(x*width) for x in novel])
        return result
    if min(len(a),len(b))<minimum:return result
    width=float(config.get('overlap_RF_bin_MHz',10.))
    aa=np.rint(a/width).astype(np.int64);bb=np.rint(b/width).astype(np.int64)
    keys=np.union1d(aa,bb)
    pa=np.array([(aa==k).mean() for k in keys]);pb=np.array([(bb==k).mean() for k in keys])
    tv=float(abs(pa-pb).sum()/2)
    center=float(abs(np.median(a)-np.median(b)))
    edges=float(max(abs(np.percentile(a,[10,90])-np.percentile(b,[10,90]))))
    result.update(changed=bool(tv>=config.get('overlap_RF_TV_threshold',.5) or max(center,edges)>=config.get('overlap_RF_shift_MHz',20.)),
        total_variation=tv,center_shift_MHz=center,quantile_shift_MHz=edges,
        bins_MHz=(keys*width).tolist(),before_probabilities=pa.tolist(),after_probabilities=pb.tolist())
    return result
