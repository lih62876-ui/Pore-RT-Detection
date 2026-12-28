"""Single-arm forward prediction with frozen native geometry, decoding and matching."""
import argparse,hashlib,sys
from pathlib import Path
KIT=Path(__file__).resolve().parent
sys.path.insert(0,str(KIT/"frozen"))
from evaluate_e import need,sha,read,put,write_rows,sources,dev_tables,panel_tables,SUFFIX
from froc_e import build_froc

def panel_forward(src,root,folder,seed,weight,info,arm):
    folder.mkdir(exist_ok=True,parents=True)
    identity = dict(arm=arm,seed=seed,implementation_sha256=sha(KIT/"arm_models.py"),weights=str(weight),model_sha256=info["model_sha256"],
                    panel_sha256=src["panel_digest"],threshold=info["threshold"],frozen=True,
                    engine_sha256=sha(Path(src["engine"].__file__)),independent_wide_forward=29)
    side,target = folder/"identity.json",folder/"predictions.npz"
    if side.is_file() and target.is_file():
        saved = read(side)
        need(all(saved.get(k)==v for k,v in identity.items()) and saved["prediction_sha256"]==sha(target)
             and saved.get("status")=="complete" and saved["n_images"]==2200,"Existing F panel identity differs")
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
                    apply_model = prepare_model(root, src, seed, weight, arm)
                batch = apply_model(wanted)
                need(set(batch)==set(wanted),"Incomplete F forward batch")
                cached = {iid+suffix:array for iid,pred in batch.items() for suffix,array in zip(SUFFIX,pred,strict=True)}
                src["engine"].save(part,cached,chunk_id)
            raw.update(cached)
            print(arm,"panel",seed,phase,start+len(wanted),"/",len(ids),flush=True)
    full = {}
    for first,group in primary.items():
        for iid in group:
            source = iid if iid+"__boxes" in raw else first
            for suffix in SUFFIX:
                full[iid+suffix] = raw[source+suffix]
    src["engine"].save(folder,full,dict(identity,n_images=len(src["ids"]),n_unique_inputs=len(primary),status="complete"))
    return target


def prepare_model(root, src, seed, weight, arm):
    """Same head, decode, padding and native input transforms as the frozen panel forward."""
    import torch
    from arm_models import install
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
    need(arm=="F", "Only F is eligible for new panel inference")
    install(model,"E1",seed)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    post=config.postprocessor.to("cuda").eval()
    def infer(wanted):
        ordered=[lookup[i] for i in wanted]
        ordered += [ordered[-1]]*((-len(ordered)) % trainer.BATCH)
        return trainer.predict(model,post,ordered,truth,"cuda")
    return infer



def run(root,out,seed,arm):
    so = out/arm/f"S{seed}"
    folder = so/arm
    dest = so/"Evaluation"
    dest.mkdir(exist_ok=True,parents=True)
    weight,dev = folder/"model.pth",folder/"validation_predictions.npz"
    summ=read(folder/"summary.json")
    need(summ["trained_epochs"]==60 and summ["optimizer_updates"]==10800 and
         summ["model_sha256"]==sha(weight) and summ["prediction_sha256"]==sha(dev),
         "Incomplete or mismatched trained model")
    src=sources(root)
    registration,films,weak=dev_tables(src,arm,dev,dict(weights=str(weight),model_sha256=sha(weight),prediction_sha256=sha(dev)))
    frozen=read(KIT/"history"/f"S{seed}"/"B"/"Evaluation"/"calibration.json")["models"]["B"]
    need(set(registration["fp_by_blank"]) == set(frozen["fp_by_blank"]) and registration["n_blanks"]==20, "Blank IDs changed")
    panel=panel_forward(src,root,so/"panel"/arm,seed,weight,registration,arm)
    registration.update(panel_prediction_sha256=sha(panel),panel_predictions=str(panel))
    scenes,blanks=panel_tables(src,arm,panel,registration["threshold"])
    need(sum(r["isolated"] for r in weak)==21,"Wrong isolated cohort")
    points,events=build_froc(src,dev,dest,arm)
    for name,table in dict(per_scene=scenes,blank_fp=blanks,dev_films=films,weak104=weak,
                           froc_points=points,froc_films=events).items():
        write_rows(dest/(name+".csv"),table)
    from score_detail import matched_pores
    matched_pores(src,arm,dev,dest,registration,films,weak,points,events)
    put(dest/"calibration.json",dict(status="complete",seed=seed,models={arm:registration},
        csv_hashes={p.name:sha(p) for p in dest.glob("*.csv")},
        froc_curve_hashes={p.name:sha(p) for p in dest.glob("*.npz")}))
    print("Frozen centre-based scoring complete",arm,seed,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(42,142,242),required=True)
    p.add_argument("--arm",choices=("F",),required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve(),a.seed,a.arm)
