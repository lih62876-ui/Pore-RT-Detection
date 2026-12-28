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


def panel_tables(src,arm,path,threshold,prior=None):
    from contextlib import nullcontext
    old=src["old"]
    scene,shared = [],{}
    with (np.load(path,allow_pickle=False) if prior is None else nullcontext(prior)) as pred:
        need(set(pred)=={iid+s for iid in src["ids"] for s in SUFFIX},"Wrong panel archive members")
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


