"""Frozen B/E centre-based scoring. Historical panel scorer and data are reused."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent
REPL = "Pore_RT_N15_BC_NearPair_Replication"
SCRIPTS = {
    "panel_bc.py": "27b4adc5b5bc08a1e05f3302c1dece3ddff16b25b724672a5213e0566dda75db",
    "support/evaluate_n60.py": "09644bf662346b9f69c4a4905422af9a395100e07f3a56d2b8ace8ad8cc5dc9c",
    "support/evaluate_hard.py": "fd6e51e49606d1b33f5de403ffd07d1db93bf1e428117c861e4e5155e372e3cd",
}
KEYS = {"per_scene":("pair_id",), "blank_fp":("blank_id",),
        "dev_films":("image_id",), "weak104":("image_id","instance_id")}
SUFFIX = ("__boxes","__scores")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    os.replace(temp,path)


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, records):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp,path)


def sources(root):
    package = root/REPL
    for name,digest in SCRIPTS.items():
        need(sha(package/name)==digest,"Changed frozen scoring dependency: "+str(package/name))
    sys.path[:0] = [str(package),str(package/"support")]
    import panel_bc
    import evaluate_hard
    import evaluate_n60
    p,engine,forward,sc = panel_bc.sources(root)
    image_rows,groups = engine.inputs(p,{"panel_sha256":panel_bc.PANEL})
    primary,independent = forward.unique_plan(engine,p,groups)
    old = sc.locked_scorer(p)
    conditions = old.load_conditions(p)
    measured = sc.measured_table(p,conditions)
    need(len(image_rows)==2200 and len(primary)==2155 and len(independent)==29,"Wrong panel inventory")
    return dict(panel=p,panel_digest=panel_bc.PANEL,engine=engine,forward=forward,old=old,sc=sc,
                primary=primary,independent=independent,conditions=conditions,measured=measured,
                ids={r["image_id"] for r in image_rows},dev=evaluate_n60,co=evaluate_n60.cohort(root),ev=evaluate_hard)


def arm_fields(record,arm):
    return {arm+"_"+key:value for key,value in record.items()}


def dev_tables(src,arm,path,model_info):
    co,ev,dev = src["co"],src["ev"],src["dev"]
    digest = sha(path)
    if "prediction_sha256" in model_info:
        need(digest==model_info["prediction_sha256"],"Wrong development prediction archive "+str(path))
    pred = dev.load_pred(path,co)
    background = {iid:ev.sorted_valid(pred,iid)[1] for iid in co["blanks"]}
    attainable = ev.operating_points(list(background.values()),20)
    if "threshold" in model_info:
        threshold = model_info["threshold"]
        need(threshold in attainable.values(),"Archived threshold not supported by reviewed blanks")
    else:
        threshold = attainable[max(attainable)]
    fp_by_blank = {iid:int(np.sum(scores>=threshold)) for iid,scores in background.items()}
    actual = sum(fp_by_blank.values())
    if "blank_fp" in model_info:
        need(actual==model_info["blank_fp"] and fp_by_blank==model_info["fp_by_blank"],"Historical blank counts differ")
    need(actual==max(attainable),"Historical cutoff and largest achievable budget differ")
    info = dict(model_info,threshold=threshold,blank_fp=actual,n_blanks=len(background),fp_by_blank=fp_by_blank,
                prediction_sha256=digest,attainable_counts=sorted(attainable),
                target_fp=20,target_achieved=(actual==20),
                cutoff_note=("Exact target reached" if actual==20 else
                    "20 is unattainable without splitting a tied score or there are fewer valid predictions. Used largest attainable count <=20."))
    films,weak = [],[]
    for iid,film in sorted(co["films"].items()):
        truth = co["truth"][iid]
        boxes,scores = ev.sorted_valid(pred,iid)
        hits = dev.match(boxes,scores,truth,threshold)
        called = int(np.count_nonzero(scores>=threshold))
        n = len(truth)
        meta = dict(group_id=film["workpiece_id"],image_id=iid)
        stats = dict(tp=len(hits),fp=called-len(hits),fn=n-len(hits),count=called,abs_error=abs(called-n))
        films.append(dict(meta,scene=film["scene"],n_gt=n,**arm_fields(stats,arm)))
        for j,g in enumerate(truth):
            gid = (iid,g["instance_id"])
            if gid in co["weak"]:
                hit = hits.get(j,{})
                stats = dict(hit=int(bool(hit)),rank=hit.get("rank"),score=hit.get("score"),distance_r=hit.get("distance_r"))
                weak.append(dict(meta,instance_id=g["instance_id"],isolated=int(gid in co["isolated"]),**arm_fields(stats,arm)))
    need(len(weak)==104 and len(films)==240 and sum(f["n_gt"] for f in films)==420,"Development denominators differ")
    return info,films,weak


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


def panel_forward(src,root,folder,seed,weight,info):
    folder.mkdir(exist_ok=True,parents=True)
    identity = dict(arm="E",seed=seed,mlce_sha256=sha(KIT/"mlce.py"),weights=str(weight),model_sha256=info["model_sha256"],
                    panel_sha256=src["panel_digest"],threshold=info["threshold"],frozen=True,
                    engine_sha256=sha(Path(src["engine"].__file__)),independent_wide_forward=29)
    side,target = folder/"identity.json",folder/"predictions.npz"
    if side.is_file() and target.is_file():
        saved = read(side)
        need(all(saved.get(k)==v for k,v in identity.items()) and saved["prediction_sha256"]==sha(target)
             and saved.get("status")=="complete" and saved["n_images"]==2200,"Existing E panel identity differs")
        return target
    primary = src["primary"]
    phases = (("primary",list(primary)),("wide_independent",[w for _,w in src["independent"]]))
    raw = {}
    apply_model = None
    for phase,ids in phases:
        for start in range(0,len(ids),512):
            wanted = ids[start:start+512]
            part = folder/"chunks"/f"{phase}_{start}"
            part.mkdir(exist_ok=True,parents=True)
            ordered_hash = hashlib.sha256(("\n".join(wanted)+"\n").encode()).hexdigest()
            chunk_id = dict(identity,role=phase,index=start,keys_sha256=ordered_hash)
            cached = src["forward"].verified_part(part,chunk_id,wanted,src["engine"])
            if cached is None:
                if apply_model is None:
                    apply_model = prepare_model(root, src, seed, weight)
                batch = apply_model(wanted)
                need(set(batch)==set(wanted),"Incomplete E forward batch")
                cached = {iid+suffix:array for iid,pred in batch.items() for suffix,array in zip(SUFFIX,pred,strict=True)}
                src["engine"].save(part,cached,chunk_id)
            raw.update(cached)
            print("E panel",seed,phase,start+len(wanted),"/",len(ids),flush=True)
    full = {}
    for first,group in primary.items():
        for iid in group:
            source = iid if iid+"__boxes" in raw else first
            for suffix in SUFFIX:
                full[iid+suffix] = raw[source+suffix]
    src["engine"].save(folder,full,dict(identity,n_images=len(src["ids"]),n_unique_inputs=len(primary),status="complete"))
    return target


def merge(left,right,keys):
    def identity(r):
        return tuple(str(r[f]) for f in keys)
    byid = {identity(r):r for r in right}
    need(len(byid)==len(right)==len(left) and {identity(r) for r in left}==set(byid),"Mismatched paired rows "+str(keys))
    joined = []
    for one in left:
        two = byid[identity(one)]
        for k in one.keys() & two.keys():
            need(str(one[k])==str(two[k]),"Conflicting source metadata "+k+" "+str(identity(one)))
        joined.append({**one,**two})
    return joined



def prepare_model(root, src, seed, weight):
    """Same head, decode, padding and native input transforms as the frozen panel forward."""
    import torch
    from mlce import install_mlce
    engine = src["engine"]
    ref = root/"Pore_RT_N15_SimBC384_S42"
    for path, signature in engine.REF.items():
        need(sha(ref/path)==signature, "Historical inference source changed: "+path)
    sys.path[:0] = [str(ref/"reference"),str(ref/"score_reference")]
    import benchmark
    from train_resolution import configure_trainer
    trainer=configure_trainer(384)
    trainer.benchmark=benchmark
    repo=root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    files=sorted(p for sub in ("src","configs") for p in (repo/sub).rglob("*")
                 if p.is_file() and p.suffix in (".py",".yml",".yaml"))
    identity=hashlib.sha256("".join(f"{p.relative_to(repo).as_posix()} {sha(p)}\n" for p in files).encode()).hexdigest()
    need(identity==engine.TREE,"Historical D-FINE source mismatch")
    sys.path.insert(0,str(repo))
    from src.core import YAMLConfig
    need(torch.cuda.device_count()==1 and "P40" in torch.cuda.get_device_name(0),"Expose one Tesla P40")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    records,truth=benchmark.load_data(src["panel"])
    need(set(records.split)=={"test"} and set(records.domain)=={"demo"},"Panel split changed")
    lookup={r.image_id:r for r in records.itertuples()}
    config=YAMLConfig(str(repo/"configs/dfine/dfine_hgnetv2_n_coco.yml"),num_classes=1,
                      eval_spatial_size=[384,384],remap_mscoco_category=False,**trainer.ablation.model_overrides(False))
    model=config.model
    install_mlce(model,seed=seed)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    post=config.postprocessor.to("cuda").eval()
    def infer(wanted):
        ordered=[lookup[i] for i in wanted]
        ordered += [ordered[-1]]*((-len(ordered)) % trainer.BATCH)
        return trainer.predict(model,post,ordered,truth,"cuda")
    return infer


def run(root,out,seed):
    from b_assets import resolve_baseline
    from froc_e import build_froc
    base=resolve_baseline(root,out,seed)
    stored,registered=base["tables"],base["registration"]
    ref=read(stored/"calibration.json")
    for name,h in ref["csv_hashes"].items():
        need(sha(stored/name)==h,"Frozen baseline table changed: "+name)
    so=out/f"S{seed}"
    dest=so/"Evaluation"
    dest.mkdir(parents=True,exist_ok=True)
    source=sources(root)
    folder=so/"E"
    weight,dev=folder/"model.pth",folder/"validation_predictions.npz"
    summ=read(folder/"summary.json")
    need(summ["trained_epochs"]==60 and summ["optimizer_updates"]==10800 and
         summ["status"]=="development_complete" and summ["model_sha256"]==sha(weight) and
         summ["prediction_sha256"]==sha(dev) and int(summ["config"]["seed"])==seed,"Invalid E training/weight")
    ei,films,weak=dev_tables(source,"E",dev,dict(weights=str(weight),model_sha256=sha(weight),prediction_sha256=sha(dev)))
    # Check that the B scores used for FROC also reproduce the frozen main operating point.
    bi,bf,bw=dev_tables(source,"B",base["dev"],registered)
    for nm,fields,new in [("dev_films",("B_tp","B_fp","B_fn","B_count"),bf),("weak104",("B_hit","isolated"),bw)]:
        key=KEYS[nm]
        old={tuple(str(r[x]) for x in key):r for r in rows(stored/(nm+".csv"))}
        for r in new:
            row=old[tuple(str(r[x]) for x in key)]
            need(all(str(row[x])==str(r[x]) for x in fields),"Frozen B development replay mismatch")
    panel=panel_forward(source,root,so/"panel/E",seed,weight,ei)
    ei.update(panel_prediction_sha256=sha(panel),panel_predictions=str(panel))
    cases,blank=panel_tables(source,"E",panel,ei["threshold"])
    merged={}
    for nm,new in dict(per_scene=cases,blank_fp=blank,dev_films=films,weak104=weak).items():
        merged[nm]=merge(rows(stored/(nm+".csv")),new,KEYS[nm])
        write_rows(dest/(nm+".csv"),merged[nm])
    need(sum(int(r["isolated"]) for r in merged["weak104"])==21,"Frozen isolated cohort changed")
    write_rows(dest/"ridge25.csv",[r for r in merged["per_scene"] if float(r["ratio"])==1.10 and
               float(r["psf"])==.6 and int(r["specific_clue"])])
    points,film_table=[],[]
    for arm,path in (("B",base["dev"]),("E",dev)):
        p,f=build_froc(source,path,dest,arm)
        points.extend(p)
        film_table.extend(f)
    write_rows(dest/"froc_points.csv",points)
    write_rows(dest/"froc_films.csv",film_table)
    put(dest/"calibration.json",dict(status="complete",seed=seed,models=dict(B=bi,E=ei),
        actual_fp_by_model={a:m["blank_fp"] for a,m in (("B",bi),("E",ei))},
        csv_hashes={f.name:sha(f) for f in sorted(dest.glob("*.csv"))},
        froc_curve_hashes={f.name:sha(f) for f in sorted(dest.glob("froc_state_*.npz"))}))
    print("Finished frozen B/E evaluation:",dest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True,choices=(42,142,242))
    args=parser.parse_args()
    run(args.root.resolve(),args.out.resolve(),args.seed)
