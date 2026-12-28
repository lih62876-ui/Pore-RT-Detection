"""Calibrate frozen heads on 20 blank films; evaluate 104 weak annotations competing with all pores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT / "support"))
import evaluate_hard as rule
import evaluate_n60 as engine


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    temp.replace(path)


def evaluate(root, dest, seed, registry):
    co = engine.cohort(root)
    blanks = sorted(co["blanks"])
    models = {}
    predictions = {}
    attainable = {}
    for arm in ("B", "C"):
        reg = registry[arm]
        path = Path(reg["predictions"])
        require(digest(path) == reg["prediction_sha256"], "Different development prediction: "+arm)
        pred = engine.load_pred(path,co)
        predictions[arm] = pred
        blank_scores = [rule.sorted_valid(pred,i)[1] for i in blanks]
        attainable[arm] = rule.operating_points(blank_scores,20)
        models[arm] = {key:reg[key] for key in ("weights","model_sha256","prediction_sha256")}
    count = max(set(attainable["B"]) & set(attainable["C"]))
    per = {}
    for arm in models:
        threshold = attainable[arm][count]
        f = {i:int((rule.sorted_valid(predictions[arm],i)[1] >= threshold).sum()) for i in blanks}
        require(sum(f.values()) == count and len(f)==20,"Invalid blank calibration "+arm)
        models[arm].update(threshold=threshold,blank_fp=count,n_blanks=20,fp_by_blank=f,
                           attainable_counts=sorted(attainable[arm]))
        per[arm] = {}
        for iid in sorted(co["films"]):
            gt = sorted(co["truth"][iid],key=lambda g:int(g["instance_id"]))
            box,score = rule.sorted_valid(predictions[arm],iid)
            hit = engine.match(box,score,gt,threshold)
            for index,g in enumerate(gt):
                key=(iid,str(g["instance_id"]))
                if key in co["weak"]:
                    per[arm][key]=hit.get(index)
    require(set(per["B"])==set(per["C"])==co["weak"] and len(co["weak"])==104,"Changed weak cohort")
    ref=json.loads((KIT/"support/B_previous.json").read_bytes())[str(seed)]
    require(models["B"]["model_sha256"]==ref["model_sha256"],"Unexpected baseline weights")
    archival=models["B"]["prediction_sha256"]==ref["prediction_sha256"]
    require(archival or registry["B"].get("source")=="development_forward_from_registered_weights","Unregistered B development forward")
    if archival and models["B"]["threshold"]==ref["threshold"]:
        require(sum(x is not None for x in per["B"].values())==ref["metrics"]["all_weak_hits"],"Historical B weak result differs")
    records=[]
    for iid,instance in sorted(co["weak"]):
        r=dict(image_id=iid,instance_id=instance,group_id=co["films"][iid]["workpiece_id"],
               isolated=int((iid,instance) in co["isolated"]))
        for arm in models:
            hit=per[arm][(iid,instance)]
            r[arm+"_hit"]=int(hit is not None)
            for fld in ("rank","distance_r","score"):
                r[arm+"_"+fld]=hit[fld] if hit is not None else ""
        records.append(r)
    dest.mkdir(parents=True,exist_ok=True)
    engine.write_csv(dest/"weak104.csv",records)
    result=dict(seed=seed,calibration="20 reviewed development blanks, highest attainable shared FP <=20, keep scores >= cutoff, no tie split",
                development_blank_ids=blanks,target_fp=20,realized_fp=count,models=models,
                weak_denominator=len(records),n_development_images=len(co["films"]),
                weak_retained={arm:sum(r[arm+"_hit"] for r in records) for arm in models},
                matching="one-to-one assignment against all annotations before restricting to frozen weak subset")
    save_json(dest/"calibration.json",result)
    print("Calibrated",seed,"FP",count,"per 20 blanks; weak hits/104",result["weak_retained"],flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int,choices=(142,242))
    a=p.parse_args()
    folder=a.out/f"S{a.seed}"
    evaluate(a.root,folder,a.seed,json.loads((folder/"models.json").read_bytes()))
