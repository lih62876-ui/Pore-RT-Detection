"""Registered centre scoring, with two additional local pair endpoints.
Never fits a panel or confirmation threshold. Uses detector predictions only.
"""
import sys
from pathlib import Path
import numpy as np

KIT=Path(__file__).resolve().parent
sys.path.insert(0,str(KIT/"frozen"))
from evaluate_e import (dev_tables, need, sha, read, put, write_rows, arm_fields, SUFFIX)
from froc_e import build_froc
from score_detail import matched_pores


def load_confirmation(src,root):
    # This is the already-reviewed 480-film N60 retrospective cohort. The support
    # copy of the frozen evaluator has a different working directory.
    ev=src['dev']
    confirmation=root/'Pore_RT_N60_B384_S42'
    need(sha(confirmation/'evaluate_n60.py')==sha(Path(ev.__file__)), 'Confirmation scoring changed')
    saved=ev.KIT
    try:
        ev.KIT=confirmation
        return ev.cohort(root,confirm=True)
    finally:
        ev.KIT=saved


def confirmation_rows(src,arm,file,threshold,co):
    dev,ev=src["dev"],src["ev"]
    pred=dev.load_pred(file,co)
    films=[];pores=[];pairs=[]
    for iid,f in sorted(co["films"].items()):
        meta=dict(group_id=f["workpiece_id"],image_id=iid,scene=f["scene"])
        gt=sorted(co["truth"][iid],key=lambda item:int(item["instance_id"]))
        boxes,scores=ev.sorted_valid(pred,iid)
        hits=dev.match(boxes,scores,gt,threshold)
        n=len(gt);count=int(np.count_nonzero(scores>=threshold))
        stats=dict(tp=len(hits),fp=count-len(hits),fn=n-len(hits),count=count,abs_error=abs(count-n))
        films.append(dict(meta,n_gt=n,**arm_fields(stats,arm)))
        for j,g in enumerate(gt):
            hit=hits.get(j,{})
            stat=dict(hit=int(bool(hit)),rank=hit.get("rank"),score=hit.get("score"),distance_r=hit.get("distance_r"))
            pores.append(dict(meta,instance_id=g["instance_id"],weak=g["weak"],
                         isolated=int((iid,g["instance_id"]) in co["isolated"]),**arm_fields(stat,arm)))
        if iid in co["near"]:
            pairs.append(dict(meta,**{arm+"_pair_two":int(len(hits)==2)}))
    need(len(films)==480 and len(pores)==840 and len(pairs)==80 and
         sum(t['isolated'] for t in pores)==34 and sum(t['weak']=='1' for t in pores)==181 and
         sum(t['scene']=='blank' for t in films)==40 and len({r['group_id'] for r in films})==40,
         "Retrospective cohort drift")
    return dict(confirmation_films=films,confirmation_pores=pores,confirmation_pairs=pairs)


def confirmation_check(tables,arm,expected):
    if expected is None:return
    films=tables['confirmation_films'];pores=tables['confirmation_pores'];pairs=tables['confirmation_pairs']
    got=dict(blank_fp=sum(r[arm+'_fp'] for r in films if r['scene']=='blank'),
             near_pair_hits=sum(r[arm+'_pair_two'] for r in pairs),
             all_weak_hits=sum(r[arm+'_hit'] for r in pores if r['weak']=='1'),
             isolated_weak_hits=sum(r[arm+'_hit'] for r in pores if r['isolated']))
    need(all(got[k]==expected[k] for k in got), f"Prior {arm} confirmation did not replay: {got}")


def export_rows(src,so,arm,seed,dev,panel,registration,films,weak,confirmation=None,co=None,expected=None):
    dest=so/'Evaluation'
    dest.mkdir(exist_ok=True,parents=True)
    registration.update(panel_prediction_sha256=sha(panel),panel_predictions=str(panel),development_predictions=str(dev))
    scenes,blanks=panel_tables(src,arm,panel,registration["threshold"])
    need(sum(r["isolated"] for r in weak)==21,"Wrong isolated cohort")
    points,events=build_froc(src,dev,dest,arm)
    tables=dict(per_scene=scenes,blank_fp=blanks,dev_films=films,weak104=weak,froc_points=points,froc_films=events)
    if confirmation is not None:
        cf=confirmation_rows(src,arm,confirmation,registration["threshold"],co)
        confirmation_check(cf,arm,expected)
        tables.update(cf)
        registration.update(confirmation_threshold=registration['threshold'],confirmation_predictions=str(confirmation),
             confirmation_prediction_sha256=sha(confirmation),confirmation_cohort_sha256=src['dev'].CLOCK,
             confirmation_status='retrospective, 40 previously used N60 backgrounds; not an independent test')
    for name,table in tables.items():write_rows(dest/(name+".csv"),table)
    matched_pores(src,arm,dev,dest,registration,films,weak,points,events)
    put(dest/"calibration.json",dict(status="complete",seed=seed,models={arm:registration},
        csv_hashes={p.name:sha(p) for p in dest.glob("*.csv")},
        froc_curve_hashes={p.name:sha(p) for p in dest.glob("*.npz")}))
    print("Frozen centre scoring",arm,seed,"PairCorrect",sum(r[arm+'_pair_correct'] for r in scenes),
          "Exact",sum(r[arm+'_exact_joint'] for r in scenes),flush=True)
    return {k:sum(r[arm+'_'+k] for r in scenes) for k in ('pair_two','wide_correct_single','wide_local_split','pair_correct','exact_joint','strict_joint')}

def panel_tables(src,arm,path,threshold):
    old=src["old"]
    scene,shared = [],{}
    with np.load(path,allow_pickle=False) as pred:
        need(set(pred.files)=={iid+s for iid in src["ids"] for s in SUFFIX},"Wrong panel archive members")
        xy = {iid:old.candidates(pred,iid,threshold) for iid in src["ids"]}
        for c,im in zip(src["conditions"],src["measured"],strict=True):
            pair,wide,blank = (c[x] for x in ("pair_id","wide_id","blank_id"))
            pl,pr = old.match(xy[pair],c)
            wl,wr = old.match(xy[wide],c)
            distances = np.linalg.norm(xy[wide]-[c["cx"],c["cy"]],axis=1)
            r = float(c["radius"])
            wide_r = float(np.sqrt(c["wide_a"]*c["wide_b"]))
            near = int(np.count_nonzero(distances<=3*r))
            accurate = int(np.count_nonzero(distances<=wide_r))
            need(0<wide_r<=3*r and pair==im["pair_id"],"Invalid paired geometry")
            hits = int(pl is not None)+int(pr is not None)
            whits = int(wl is not None)+int(wr is not None)
            obs = src["sc"].state(hits,near>=2,whits)
            obs.update(strict_joint=int(hits==2 and near<2),wide_correct_single=int(near==1 and accurate==1),
                       wide_correct_single_film=int(len(distances)==1 and accurate==1),wide_center_hit=int(accurate>0),wide_near_count=near,
                       pair_alarm_count=len(xy[pair]),wide_alarm_count=len(xy[wide]),wide_outside_3r=len(xy[wide])-near,
                       pair_left_rank=pl,pair_right_rank=pr,wide_left_rank=wl,wide_right_rank=wr)
            pair_d = np.linalg.norm(xy[pair]-[c["cx"],c["cy"]],axis=1)
            local = int(np.count_nonzero(pair_d<=3*r))
            # Both independent centres have to be in the same 3r neighbourhood.
            need(all(rank is None or pair_d[rank-1]<=3*r for rank in (pl,pr)), "Matched centre outside 3r")
            correct = int(hits==2 and obs["wide_correct_single"])
            obs.update(pair_local_count=local, pair_correct=correct, exact_joint=int(correct and local==2))
            need(obs["exact_joint"]<=correct<=obs["strict_joint"], "Invalid joint count ordering")
            for nm in ("boxes","scores"):
                equal = delta = None
                if im["pair_wide_same_pixels"]:
                    a,b = pred[pair+"__"+nm],pred[wide+"__"+nm]
                    equal = int(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes())
                    if a.shape==b.shape:
                        delta = float(np.abs(a.astype(float)-b.astype(float)).max(initial=0))
                obs[nm+"_equal"],obs[nm+"_max_abs_diff"] = equal,delta
            meta = {x:im[x] for x in ("group_id","block_id","pair_id","wide_id","blank_id","ratio","psf",
                                      "specific_clue","pair_wide_same_pixels","clue","raw_dip_z","paired_contrast_dn")}
            scene.append(dict(meta,radius=r,wide_equivalent_radius=wide_r,**arm_fields(obs,arm)))
            shared[blank] = dict(group_id=c["group_id"],blank_id=blank,**{arm+"_fp":len(xy[blank])})
    need(len(scene)==1080 and len(shared)==40,"Wrong panel exposure count")
    return scene,[shared[b] for b in sorted(shared)]


