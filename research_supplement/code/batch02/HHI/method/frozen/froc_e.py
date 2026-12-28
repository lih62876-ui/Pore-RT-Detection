"""Exact one-to-one center FROC: thresholds never split a score tie, FP denominator is 240 films."""
from collections import defaultdict
import numpy as np

BUDGETS=(.25,.5,1.,2.)
EVENTS=("tp","fp","weak_tp","isolated_tp")
DEN=("films","gt","weak_gt","isolated_gt")


def film_at(src,iid,boxes,scores,threshold):
    co=src["co"]
    truth=co["truth"][iid]
    matches=src["dev"].match(boxes,scores,truth,threshold)
    found={(iid,truth[i]["instance_id"]) for i in matches}
    n=int(np.count_nonzero(scores>=threshold))
    return np.array([len(found),n-len(found),len(found & co["weak"]),len(found & co["isolated"])],dtype=np.int32)


def build_froc(src,path,dest,arm):
    co=src["co"]
    pred=src["dev"].load_pred(path,co)
    groups=sorted({r["workpiece_id"] for r in co["films"].values()})
    films=sorted(co["films"])
    byid={iid:groups.index(co["films"][iid]["workpiece_id"]) for iid in films}
    valid={iid:src["ev"].sorted_valid(pred,iid) for iid in films}
    den=np.zeros((len(groups),4),dtype=np.int32)
    schedule=defaultdict(list)
    for iid in films:
        ids={(iid,g["instance_id"]) for g in co["truth"][iid]}
        den[byid[iid]] += [1,len(ids),len(ids & co["weak"]),len(ids & co["isolated"])]
        for score in np.unique(valid[iid][1]):
            schedule[float(score)].append(iid)
    if list(den.sum(0)) != [240,420,104,21]:
        raise ValueError("FROC cohort differs from registered development data")
    limits=[max(2.,max(schedule,default=1.)+1.)]
    counts={iid:np.zeros(4,dtype=np.int32) for iid in films}
    totals=np.zeros_like(den)
    curve=[totals.copy()]
    for score in sorted(schedule,reverse=True):
        # Re-match all candidates within one film at the common boundary, allowing optimal reassignment.
        for iid in schedule[score]:
            new=film_at(src,iid,*valid[iid],score)
            totals[byid[iid]]+=new-counts[iid]
            counts[iid]=new
        limits.append(score)
        curve.append(totals.copy())
        if (totals[:,1] > max(BUDGETS)*den[:,0]).all():
            break
    values=np.asarray(curve)
    thresholds=np.asarray(limits)
    if np.any(np.diff(values[:,:,1],axis=0)<0) or np.any(np.diff(values[:,:,0],axis=0)<0):
        raise ValueError("Non-monotone FP or total matched count")
    np.savez_compressed(dest/f"froc_state_{arm}.npz",group_ids=groups,thresholds=thresholds,
                        values=values,den=den,event_fields=EVENTS,den_fields=DEN)
    points,rows=[],[]
    for budget in BUDGETS:
        idx=np.flatnonzero(values[:,:,1].sum(1)<=len(films)*budget)[-1]
        threshold=float(thresholds[idx])
        hits,fp,w,iso=map(int,values[idx].sum(0))
        points.append(dict(model=arm,budget=budget,threshold=threshold,fp=fp,n_films=240,
                           actual_fp=fp/240,tp=hits,n_gt=420,weak_tp=w,n_weak=104,isolated_tp=iso,n_isolated=21))
        for iid in films:
            stats=film_at(src,iid,*valid[iid],threshold)
            ids={(iid,g["instance_id"]) for g in co["truth"][iid]}
            rows.append(dict(model=arm,budget=budget,threshold=threshold,image_id=iid,
                             group_id=groups[byid[iid]],tp=int(stats[0]),fp=int(stats[1]),
                             weak_tp=int(stats[2]),isolated_tp=int(stats[3]),n_gt=len(ids),
                             n_weak=len(ids & co["weak"]),n_isolated=len(ids & co["isolated"])))
    return points,rows


def resample(archive,bg,draws):
    """Reselect each score threshold within each background bootstrap resample, preserving FP budget."""
    with np.load(archive,allow_pickle=False) as z:
        if list(z["group_ids"])!=bg or list(z["event_fields"])!=list(EVENTS):
            raise ValueError("FROC background order differs")
        values=z["values"]; den=z["den"].astype(np.int32)
    results={b:[] for b in BUDGETS}
    fp=values[:,:,1]
    for start in range(0,len(draws),256):
        freq=draws[start:start+256].astype(np.int32)
        denom=freq@den
        for b in BUDGETS:
            at=np.zeros(len(freq),dtype=np.int64)
            hi=np.full(len(freq),len(values),dtype=np.int64)
            # Rightmost threshold index whose cumulative error count fits the sampled film budget.
            while (hi-at>1).any():
                mid=(hi+at)//2
                valid=(fp[mid]*freq).sum(1)<=b*denom[:,0]
                at=np.where(valid,mid,at)
                hi=np.where(valid,hi,mid)
            total=(values[at]*freq[:,:,None]).sum(1)
            numer=total[:,[0,1,2,3]]
            norm=denom[:,[1,0,2,3]]
            ratios=np.divide(numer,norm,out=np.full(numer.shape,np.nan),where=norm>0)
            results[b].append(ratios)
    return {b:np.concatenate(vals,axis=0) for b,vals in results.items()}
