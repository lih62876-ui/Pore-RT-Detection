"""Measure frozen B and E single-image FP32 forward times on the same 20 calibration backgrounds."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from b_assets import resolve_baseline, digest
from mlce import install_mlce


def main(root,out,seed):
    assets=resolve_baseline(root,out,seed)
    s=out/f"S{seed}"
    val=json.loads((s/"Evaluation/calibration.json").read_bytes())["models"]
    files={"B":assets["weight"],"E":s/"E/model.pth"}
    source=root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    sys.path.insert(0,str(source))
    from src.core import YAMLConfig
    data=next(p/"03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15" for p in (
        root/"Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3",root/"Pore_RT_Checkpoint_S3")
        if (p/"03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15/original/records.csv").is_file())
    models={}
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for arm,path in files.items():
        if digest(path)!=val[arm]["model_sha256"]:
            raise ValueError(f"Different timing model {path}")
        cfg=YAMLConfig(str(source/"configs/dfine/dfine_hgnetv2_n_coco.yml"), num_classes=1,
                       eval_spatial_size=[384,384], remap_mscoco_category=False, HGNetv2={"pretrained":False})
        model=cfg.model
        if arm=="E":
            install_mlce(model,seed=seed)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        models[arm]=model.eval().to("cuda")
    with (data/"original/records.csv").open(encoding="utf-8-sig",newline="") as f:
        rec={r["image_id"]:r for r in csv.DictReader(f) if r["split"]=="val"}
    ids=sorted(assets["registration"]["fp_by_blank"])
    if len(ids)!=20 or len({rec[i]["workpiece_id"] for i in ids})!=20:
        raise ValueError("The timing cohort changed")
    expected=json.loads((data/"e2_input_audit.json").read_bytes())["expected_sha256"]
    imgs=[]
    for iid in ids:
        row=rec[iid]
        rel=row["image_path"]
        path=data/"original"/rel
        if digest(path)!=expected["original/"+rel]:
            raise ValueError("Unregistered development input "+iid)
        with Image.open(path) as im:
            gray=np.asarray(im,dtype=np.float32)/255
        if int(row["polarity"])==-1:
            gray=1-gray
        ny,nx=gray.shape
        image=Image.fromarray(np.rint(gray*255).astype(np.uint8))
        gray=np.array(image.resize((nx*3,ny*3),Image.Resampling.BILINEAR),dtype=np.float32)/255
        y,x=(384-ny*3)//2,(384-nx*3)//2
        canvas=np.full((384,384),.5,dtype=np.float32)
        canvas[y:y+ny*3,x:x+nx*3]=np.clip(gray-np.median(gray)+.5,0,1)
        imgs.append(torch.tensor(canvas,device="cuda")[None,None].repeat(1,3,1,1))
    timing=[]
    with torch.inference_mode():
        for i in range(12):
            for m in models.values():
                m(imgs[i%len(imgs)])
        torch.cuda.synchronize()
        for index,(iid,image) in enumerate(zip(ids,imgs,strict=True)):
            result={k:[] for k in models}
            for repeat in range(8):
                for arm in ("BE" if (index+repeat)%2==0 else "EB"):
                    start=torch.cuda.Event(enable_timing=True)
                    stop=torch.cuda.Event(enable_timing=True)
                    start.record()
                    models[arm](image)
                    stop.record()
                    stop.synchronize()
                    result[arm].append(start.elapsed_time(stop))
            row=dict(group_id=rec[iid]["workpiece_id"],image_id=iid)
            for arm,v in result.items():
                if not np.isfinite(v).all() or min(v)<=0:
                    raise ValueError("Invalid CUDA timing measurement")
                row[arm+"_ms"]=float(np.median(v))
                row[arm+"_repeats_ms"]=json.dumps(v)
            timing.append(row)
    p=s/"Performance/timing_by_background.csv"
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(timing[0])); w.writeheader();w.writerows(timing)
    tmp.replace(p)
    print(f"S{seed}: paired P40 inference timing on 20 frozen backgrounds",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,required=True,choices=(42,142,242))
    args=cli.parse_args()
    main(args.root,args.out,args.seed)
