"""Frozen pixel-centre evaluation of N15 B and equal-budget N60 B at 384 px."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

KIT = Path(__file__).resolve().parent
ARMS = ("N15", "N60")
B_DIR = Path("Pore_RT_N15_Resolution_Results/384/S42")
OLD = "Pore_RT_N15_BlankSampler384_S42"
SIM = "Pore_RT_N15_SimBC384_S42"
DLOCK = "42f5151a09a00aee83140d1c504f7270c0f29f2c655280cfa1dfefc629b44c42"
CLOCK = "d08c72510185b681a9aebec5f88d0bfafe3a564dbe7f8e63221fd69d5067ad98"
B_WEIGHT = "a172054aa96da0f812c0c721e1e3fdb48eef5f4d226da84d993d507f274a2072"
B_PRED = "7ff8d7d3b850d942b31e765efafd5f01c21ff2367361e34ece7a7a7f68cbe7f0"
ENGINE = {
    "evaluate_hard.py":"fd6e51e49606d1b33f5de403ffd07d1db93bf1e428117c861e4e5155e372e3cd",
    "confirm_hard.py":"2eabc1b1e544a4005f53b3b09de69b4573544a41271bbcf00904c2481846539f",
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def cohort(root, confirm=False):
    if confirm:
        dest=KIT/"confirmation_cohort"
        require(sha(dest/"lock.json")==CLOCK,"New cohort lock differs")
        lock=read(dest/"lock.json")
        for f,h in lock["files"].items():
            require(sha(dest/f)==h,"Changed new simulation: "+f)
        films=read_csv(dest/"records.csv")
        for row in films:
            require(row["split"]=="test" and row["domain"]=="demo","New split changed")
            row["scene"]=row["image_id"].removeprefix(row["workpiece_id"]+"_")
            require((row["scene"]=="blank")==(row["normal_reviewed"]=="1"),"Blank review mismatch")
        truth=read_csv(dest/"instances.csv")
    else:
        path=root/OLD/"evaluation_cohort.json"
        require(sha(path)==DLOCK,"Development lock differs")
        lock=read(path)
        for key in ("films", "instances"):
            file=root/SIM/"strata"/(key+".csv")
            require(sha(file)==lock["sources"][SIM+"\\strata\\"+file.name],"Development references changed")
        films=read_csv(root/SIM/"strata/films.csv")
        truth=read_csv(root/SIM/"strata/instances.csv")
        require(sorted(r["image_id"] for r in films)==sorted(lock["image_ids"]),"Development films mismatch")
    images={r["image_id"]:r for r in films}
    by_image=defaultdict(list)
    isolated=set()
    all_weak=set()
    for g in truth:
        i=g["image_id"]
        require(i in images and g["weak"] in ("0","1",""),"Unregistered annotation")
        by_image[i].append(g)
        if g["weak"]=="1":
            all_weak.add((i,g["instance_id"]))
    for i, film in images.items():
        gs=by_image[i]
        require((not gs)==(i in lock["blank_ids"]),"Nonblank in review list")
        require(len({g["instance_id"] for g in gs})==len(gs),"Duplicate annotation")
        if len(gs)==1 and gs[0]["weak"]=="1":
            isolated.add((i,gs[0]["instance_id"]))
    require(isolated=={(c["image_id"],str(c["instance_id"])) for c in lock["cases"]},"Isolated cohort differs")
    near={i for i,f in images.items() if f["scene"] in ("pair055","pair085")}
    require(all(len(by_image[i])==2 for i in near),"Near pairs must contain two holes")
    if confirm:
        require(all_weak=={(c["image_id"],str(c["instance_id"])) for c in lock["all_weak_cases"]}
                and near==set(lock["near_pair_images"]),"Incomplete new cohort references")
    expected=(480,840,34,181,80,40) if confirm else (240,420,21,104,40,20)
    require((len(images),len(truth),len(isolated),len(all_weak),len(near),len(lock["blank_ids"]))==expected,
            "Unexpected denominator")
    return dict(films=images,truth=by_image,isolated=isolated,weak=all_weak,near=near,blanks=lock["blank_ids"])

def match(boxes, scores, truth, threshold):
    """Maximize number of independent 1r matches, then minimize total normalized distance."""
    chosen=np.flatnonzero(scores>=threshold)
    if not truth or not len(chosen):
        return {}
    xy=(boxes[chosen,:2]+boxes[chosen,2:]-1.0)/2
    sites=np.array([[float(g["cx_px"]),float(g["cy_px"])] for g in truth])
    radii=np.array([float(g["radius_px"]) for g in truth])
    require(np.isfinite(sites).all() and np.isfinite(radii).all() and (radii>0).all(),"Invalid pore geometry")
    d=np.linalg.norm(sites[:,None,:]-xy[None,:,:],axis=-1)/radii[:,None]
    n=len(sites)
    cost=np.full((n,len(xy)+n),float(n+1))
    cost[:,:len(xy)]=np.where(d<=1,d,2*(n+1))
    rows,cols=linear_sum_assignment(cost)
    return {int(i):dict(rank=int(chosen[j])+1,score=float(scores[chosen[j]]),distance_r=float(d[i,j]))
            for i,j in zip(rows,cols) if j<len(xy)}

def load_pred(path, co):
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={i+t for i in co["films"] for t in ("__boxes","__scores")},"Wrong cohort predictions")
        return dict(z)

def choose_threshold(ev, pred, ids):
    scores=np.concatenate([ev.sorted_valid(pred,i)[1] for i in ids])
    levels,counts=np.unique(scores,return_counts=True)
    points=[(0,float(np.nextafter(scores.max(),np.inf)) if len(scores) else 2.0)]
    points.extend((int(n),float(t)) for n,t in zip(np.cumsum(counts[::-1]),levels[::-1]))
    exact=next((t for n,t in points if n==20),None)
    bracket=dict(below=max(p for p in points if p[0]<20),
                 above=next((p for p in points if p[0]>20),None))
    return exact,bracket

def label(old,new):
    return ("both" if new else "lost") if old else ("gained" if new else "neither")

def compare(ev, co, predictions, thresholds, out):
    pore_rows, pair_rows, blank_rows=[],[],[]
    metrics={arm:dict(isolated_weak_hits=0,isolated_weak_total=len(co["isolated"]),
                      all_weak_hits=0,all_weak_total=len(co["weak"]),near_pair_hits=0,near_pair_total=len(co["near"]),
                      blank_fp=0,n_blanks=len(co["blanks"])) for arm in ARMS}
    changes={target:{cat:[] for cat in ("gained","lost","both","neither")} for target in ("isolated_weak","all_weak","near_pairs")}
    for iid,film in sorted(co["films"].items()):
        gt=sorted(co["truth"][iid], key=lambda g:int(g["instance_id"]))
        common=dict(image_id=iid,workpiece_id=film["workpiece_id"],scene=film["scene"])
        blank=dict(common)
        found={}
        for arm in ARMS:
            boxes,scores=ev.sorted_valid(predictions[arm],iid)
            found[arm]=match(boxes,scores,gt,thresholds[arm])
            if iid in co["blanks"]:
                blank[arm+"_fp"]=int((scores>=thresholds[arm]).sum())
                metrics[arm]["blank_fp"]+=blank[arm+"_fp"]
        if iid in co["blanks"]:
            blank_rows.append(blank)
        for n,g in enumerate(gt):
            key=(iid,g["instance_id"])
            row=dict(common,instance_id=g["instance_id"],weak=g["weak"],isolated_weak=key in co["isolated"])
            for arm in ARMS:
                chosen=found[arm].get(n,{})
                row[arm+"_retained"]=bool(chosen)
                for field in ("rank","score","distance_r"):
                    row[arm+"_"+field]=chosen.get(field)
                if chosen and key in co["weak"]:
                    metrics[arm]["all_weak_hits"]+=1
                    metrics[arm]["isolated_weak_hits"]+=int(key in co["isolated"])
            state=row["change"]=label(row["N15_retained"],row["N60_retained"])
            for target in ("isolated_weak","all_weak"):
                if key in co["isolated" if target=="isolated_weak" else "weak"]:
                    changes[target][state].append(dict(id="#".join(key),background=film["workpiece_id"]))
            pore_rows.append(row)
        if iid in co["near"]:
            p=dict(common,instance_ids=",".join(g["instance_id"] for g in gt))
            for arm in ARMS:
                p[arm+"_both"]=len(found[arm])==2
                p[arm+"_ranks"]=",".join(str(found[arm].get(i,{}).get("rank","")) for i in range(2))
                metrics[arm]["near_pair_hits"]+=int(p[arm+"_both"])
            p["change"]=label(p["N15_both"],p["N60_both"])
            changes["near_pairs"][p["change"]].append(dict(id=iid,background=film["workpiece_id"]))
            pair_rows.append(p)
    for arm in ARMS:
        m=metrics[arm]
        m["fp_per_blank"]=m["blank_fp"]/m["n_blanks"]
    for filename, rows in (("per_pore.csv",pore_rows),("near_pairs.csv",pair_rows),("blank_fp.csv",blank_rows)):
        write_csv(out/filename,rows)
    return dict(metrics=metrics, thresholds=thresholds, changes=changes,
                matching="All pores in the image compete for thresholded boxes including nonweak and unknown pores. One-to-one maximum cardinality, then minimum sum of distance/r. Closed radius 1r in native pixel-center indices; no IoU cutoff. Distinct candidate ranks for a complete near pair.")

def md(out, summary, conclusion):
    s=["# N60 与 N15 同预算模拟气孔定位比较","",conclusion,"",
       "| 训练背景 | 分数阈值 | 空白误报框 / 张 | 平均误报/张空白 | 孤立弱孔 | 全部弱孔 | 近邻双孔完整组 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        m=summary["metrics"][a]
        s.append(f"| {a} | {summary['thresholds'][a]:.9g} | {m['blank_fp']}/{m['n_blanks']} | {m['fp_per_blank']:.3f} | {m['isolated_weak_hits']}/{m['isolated_weak_total']} | {m['all_weak_hits']}/{m['all_weak_total']} | {m['near_pair_hits']}/{m['near_pair_total']} |")
    for endpoint, title in (("isolated_weak","孤立弱孔"),("all_weak","全部弱孔"),("near_pairs","双孔完整组")):
        s+=["","## "+title,""]
        for state,ch in (("gained","新增"),("lost","丢失")):
            ids=summary["changes"][endpoint][state]
            s.append(f"- {ch} {len(ids)} 个，"+("、".join(f"{r['id']}（{r['background']}）" for r in ids) or "无")+"。")
    s+=["","采用原图坐标和等效半径；同图全部标注共同做一对一匹配，确保一个候选只能定位一个孔。分母计入全部确认空白图。结果限于种子 42 的模拟条件。",""]
    (out/"结果.md").write_text("\n".join(s),encoding="utf8")

def new_inference(root,co):
    import torch
    import confirm_hard
    ref=root/SIM
    for f,h in confirm_hard.REF_HASHES.items():
        require(sha(ref/f)==h,"Frozen inference engine changed: "+f)
    sys.path[:0]=[str(ref/"reference"),str(ref/"score_reference")]
    import benchmark
    from train_resolution import configure_trainer
    trainer=configure_trainer(384)
    trainer.benchmark=benchmark
    source=root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    files=sorted(f for sub in ("src","configs") for f in (source/sub).rglob("*") if f.is_file() and f.suffix in (".py",".yml",".yaml"))
    tree=hashlib.sha256("".join(f"{f.relative_to(source).as_posix()} {sha(f)}\n" for f in files).encode()).hexdigest()
    require(tree=="b458bbfb6e500cfe53fc2b47bcd39b28f0c7acf38d8b1f33c383cab806d5a1d5","D-FINE source differs")
    sys.path.insert(0,str(source))
    from src.core import YAMLConfig
    require(torch.cuda.device_count()==1, "Expose one GPU during inference")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    records, truth=benchmark.load_data(KIT/"confirmation_cohort")
    require(set(records.image_id)==set(co["films"]) and set(records.split)=={"test"} and set(records.domain)=={"demo"},
            "Wrong confirmation images")
    rows=list(records.itertuples())
    def predict(weight):
        conf=YAMLConfig(str(source/"configs/dfine/dfine_hgnetv2_n_coco.yml"),num_classes=1,
                        remap_mscoco_category=False,eval_spatial_size=[384,384],**trainer.ablation.model_overrides(False))
        model=conf.model
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
        raw=trainer.predict(model.to("cuda"),conf.postprocessor.to("cuda"),rows,truth,"cuda")
        return {iid+"__"+key:arr for iid,(b,s) in raw.items() for key,arr in (("boxes",b),("scores",s))}
    return predict

def dev_decision(metrics):
    delta=metrics["N60"]["isolated_weak_hits"]-metrics["N15"]["isolated_weak_hits"]
    overall=metrics["N60"]["all_weak_hits"]-metrics["N15"]["all_weak_hits"]
    confirm=delta>0 and overall>0
    note=f"在相同空白误报总数下，N60 相对 N15 的孤立弱孔净变化 {delta:+d} 个，全部弱孔净变化 {overall:+d} 个。"
    if delta==1:
        note+="孤立弱孔仅净增 1 个，列为初步变化，当前保留 N15 基线。"
    note+=("按登记使用冻结权重和阈值确认。" if confirm else "未达到两个弱孔终点同向净增长的确认条件，保留 N15，结束本轮背景数量实验。")
    return confirm,note

def run(root, out):
    old=root/OLD
    require(all(sha(old/f)==h for f,h in ENGINE.items()),"Prior evaluation code changed")
    sys.path.insert(0,str(old))
    import evaluate_hard as ev
    model_dirs={"N15":root/B_DIR,"N60":out/"n60"}
    dev,conf_dir=out/"development",out/"confirmation"
    dev.mkdir(exist_ok=True)
    conf_dir.mkdir(exist_ok=True)
    dev_co=cohort(root)
    weights={a:folder/"model.pth" for a,folder in model_dirs.items()}
    weights_sha={a:sha(f) for a,f in weights.items()}
    paths={a:folder/"validation_predictions.npz" for a,folder in model_dirs.items()}
    pred_sha={a:sha(f) for a,f in paths.items()}
    require(weights_sha["N15"]==B_WEIGHT and pred_sha["N15"]==B_PRED,"Unregistered original B")
    reg=read(model_dirs["N60"]/"summary.json")
    require(reg["model_sha256"]==weights_sha["N60"] and reg["prediction_sha256"]==pred_sha["N60"],"N60 archive changed")
    preds={a:load_pred(f,dev_co) for a,f in paths.items()}
    points={a:choose_threshold(ev,pred,dev_co["blanks"]) for a,pred in preds.items()}
    thresholds={a:points[a][0] for a in ARMS}
    common=dict(development_lock_sha256=DLOCK,weight_sha256=weights_sha,
                development_prediction_sha256=pred_sha,evaluator_sha256=sha(Path(__file__)))
    if any(t is None for t in thresholds.values()):
        result=dict(status="working_point_unattainable",thresholds=thresholds,confirm=False,adjacent_points={
            a:val[1] for a,val in points.items()},**common)
        rows=[]
        for iid in dev_co["blanks"]:
            row={"image_id":iid}
            for arm in ARMS:
                scores=ev.sorted_valid(preds[arm],iid)[1]
                for side,p in points[arm][1].items():
                    row[arm+"_"+side+"_fp"]=int((scores>=p[1]).sum()) if p is not None else None
            rows.append(row)
        write_csv(dev/"blank_fp.csv",rows)
        write(dev/"summary.json",result)
        msg="开发空白图无法用单一分数阈值准确达到 20 个误报框。保留并列候选，终止主比较与新背景确认。"
        detail="\n".join(f"- {arm}，20 个误报阈值 {thresholds[arm]}，相邻可达点（误报数、阈值）{points[arm][1]}。" for arm in ARMS)
        (dev/"结果.md").write_text(msg+"\n\n"+detail+"\n",encoding="utf8")
        write(conf_dir/"summary.json",dict(status="not_triggered",reason=msg,thresholds=thresholds,
              weight_sha256=weights_sha,development_sha256=sha(dev/"summary.json"),cohort_sha256=CLOCK))
        return
    result=compare(ev,dev_co,preds,thresholds,dev)
    md15=result["metrics"]["N15"]
    reference=read(KIT/"evaluation/known_N15_development.json")
    require(all(m["blank_fp"]==20 for m in result["metrics"].values()) and md15==reference["metrics"]
            and thresholds["N15"]==reference["threshold"] and reference["pred_sha256"]==pred_sha["N15"],
            "Unable to reproduce original B operating point and three registered endpoint counts")
    trigger,msg=dev_decision(result["metrics"])
    result.update(status="development_complete",confirm=trigger,recommendation=msg,**common)
    md(dev,result,msg)
    write(dev/"summary.json",result)
    frozen=dict(weight_sha256=weights_sha,thresholds=thresholds,cohort_sha256=CLOCK,
                development_sha256=sha(dev/"summary.json"))
    if not trigger:
        require(not any(conf_dir.glob("*.npz")),"Unexpected test predictions on negative development gate")
        write(conf_dir/"summary.json",dict(status="not_triggered",reason=msg,**frozen))
        return
    conf=cohort(root,True)
    fresh={}
    predict=None
    for arm in ARMS:
        p=conf_dir/(arm+"_predictions.npz")
        side=conf_dir/(arm+"_identity.json")
        if not side.exists():
            if predict is None:
                predict=new_inference(root,conf)
            arr=predict(weights[arm])
            tmp=p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**arr)
            tmp.replace(p)
            write(side,dict(identity=frozen,arm=arm,prediction_sha256=sha(p)))
        identity=read(side)
        require(identity["identity"]==frozen and identity["arm"]==arm and identity["prediction_sha256"]==sha(p),
                "Prospective replay has different registration")
        fresh[arm]=load_pred(p,conf)
    confirmation=compare(ev,conf,fresh,thresholds,conf_dir)
    mc=confirmation["metrics"]
    diffs={field:mc["N60"][field]-mc["N15"][field] for field in ("isolated_weak_hits","all_weak_hits","blank_fp")}
    message=(f"在登记的未见模拟背景上使用开发阈值。N60 相对 N15 的孤立弱孔净变化 {diffs['isolated_weak_hits']:+d} 个，"
             f"全部弱孔净变化 {diffs['all_weak_hits']:+d} 个，40 张空白图上的误报数变化 {diffs['blank_fp']:+d} 个。")
    if result["metrics"]["N60"]["isolated_weak_hits"]-md15["isolated_weak_hits"]==1:
        message+="开发集仅净增 1 个孤立弱孔，作为单种子初步变化报告，继续保留 N15 基线。"
    elif diffs["isolated_weak_hits"]>0 and diffs["all_weak_hits"]>0 and diffs["blank_fp"]<=0:
        message+="两个弱孔终点在新背景上仍同向改善，实际空白误报未增加；值得另作跨种子验证。"
    else:
        message+="新背景尚不支持两个弱孔终点同时改善且误报受控，保留 N15。"
    confirmation.update(status="confirmation_complete",recommendation=message,**frozen)
    md(conf_dir,confirmation,message)
    write(conf_dir/"summary.json",confirmation)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
