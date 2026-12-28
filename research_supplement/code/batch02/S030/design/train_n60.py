"""N60 background diversity on the registered gray-384 simulated ordinary-paste B recipe."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

KIT = Path(__file__).resolve().parent
BASE = Path("Pore_RT_N15_Resolution_Results/384/S42")
BASE_SHA = "a172054aa96da0f812c0c721e1e3fdb48eef5f4d226da84d993d507f274a2072"
PRED_SHA = "7ff8d7d3b850d942b31e765efafd5f01c21ff2367361e34ece7a7a7f68cbe7f0"
SLOTS_SHA = "e5bbe4863f59074861c5d13e14539753d0ae28dfa390a28617d658fa95b8b2c1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    temp = path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(temp, index=False, lineterminator="\n")
    temp.replace(path)


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ObservedViews:
    """Count the exact view IDs returned to the unchanged original training loop."""
    def __init__(self, views):
        self.views = views
        self.indices = []

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        self.indices.append(i)
        return self.views[i]


def load_recipe(root, original):
    reference = root / "Pore_RT_N15_SimBC384_S42/reference"
    sys.path.insert(0, str(reference))
    from train_resolution import configure_trainer
    trainer = configure_trainer(384)
    cfg = original["config"]
    require(sha(Path(trainer.__file__)) == cfg["training_code_sha256"] and
            sha(Path(trainer.ablation.__file__)) == cfg["ablation_code_sha256"],
            "Original B detector/training source differs")
    keys = ("Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3", "Pore_RT_Checkpoint_S3")
    code = next((root/key/"03_Current/Pore_RT_S1/work/e2_pilot" for key in keys
                 if (root/key/"03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15").is_dir()), None)
    require(code, "Cannot find S3 N15 input")
    data = code/"inputs/N15"
    lock = reference/"engine/source_lock.json"
    require(sha(lock) == cfg["s3_source_lock_sha256"], "Original S3 engine lock differs")
    for parent, entries in ((code,read(lock)),(data,read(data/"e2_input_audit.json")["expected_sha256"])):
        for rel, digest in entries.items():
            require(sha(parent/rel) == digest, f"Input or source changed: {parent/rel}")
    source = root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    tree = sorted(f for folder in ("src","configs") for f in (source/folder).rglob("*")
                  if f.is_file() and f.suffix in {".py",".yaml",".yml"})
    digest = hashlib.sha256("".join(f"{f.relative_to(source).as_posix()} {sha(f)}\n" for f in tree).encode()).hexdigest()
    require(digest == cfg["source_tree_sha256"] and
            (source.parent/"SOURCE_COMMIT.txt").read_text().strip()==cfg["source_commit"], "D-FINE source mismatch")
    sys.path[:0] = [str(code), str(source)]
    import benchmark
    import round2_runtime
    from src.core import YAMLConfig
    trainer.benchmark, trainer.runtime = benchmark, round2_runtime
    return trainer, data, source, YAMLConfig


def validate_slots(baseline, manifest, views, dev):
    require(len(views)==len(manifest)==len(baseline)==1440, "View budget differs")
    require(manifest.image_id.nunique()==1440 and baseline.image_id.nunique()==360, "Source multiplicities differ")
    counts = Counter(manifest.workpiece_id)
    require(len(counts)==60 and set(counts.values())=={24} and
            set(baseline.workpiece_id).issubset(counts) and not set(counts).intersection(dev.workpiece_id),
            "N60 background counts or partition differs")
    for col in ("slot","stream","reference_count","variant"):
        require(baseline[col].tolist()==manifest[col].tolist(), f"Slot layout changed: {col}")
    require(not manifest.augmentation_seed.fillna("").astype(str).ne("").any(),"Unexpected extra augmentation")
    require(sum(len(v[1]["boxes"])!=int(n) for v,n in zip(views,manifest.reference_count,strict=True))==0,
            "Encoded boxes differ from slot manifest")
    grouped=manifest.assign(positive=manifest.reference_count.gt(0)).groupby("workpiece_id").positive.sum()
    require((grouped==20).all(), "Expected each of 60 backgrounds to supply 20 positive/4 blank images")
    return counts


def run(root, out):
    from n60_data import build_views
    root, out = root.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = root/BASE
    original = read(base/"summary.json")
    require(original["model_sha256"]==BASE_SHA==sha(base/"model.pth") and sha(base/"validation_predictions.npz")==PRED_SHA
            and sha(base/"training_view_manifest.csv")==SLOTS_SHA and original["optimizer_updates"]==10800,
            "Original seed-42 gray384 baseline differs")
    cfg=original["config"]
    expected=dict(arm="B",seed=42,model="D-FINE-N",stride8=False,sqrt_quality=False,epochs=60,
                  views_per_epoch=1440,input_size=384,batch_size=8,optimizer="AdamW",weight_decay=.0001,
                  gradient_clip=.1,head_lr=.0001,backbone_lr=.00001,precision="FP32",checkpoint="final epoch")
    require(all(cfg[k]==v for k,v in expected.items()), "Baseline recipe mismatch")
    from importlib.metadata import version
    require(all(version(k)==v for k,v in cfg["packages"].items()), "Original B runtime package versions differ")
    require(torch.cuda.device_count()==1 and "P40" in torch.cuda.get_device_name(0), "Expected one visible Tesla P40")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    trainer,data,source,YAMLConfig=load_recipe(root,original)
    t = trainer
    coco=root/"Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth"
    require(sha(coco)==t.COCO_SHA256==cfg["coco_sha256"], "COCO initialization differs")
    records,truth,_,_=t.runtime.prepared_inputs(data)
    dev=records[records.split.eq("val")]
    require(len(dev)==240 and len(dev.workpiece_id.unique())==20,"Unexpected development partition")
    slots=pd.read_csv(base/"training_view_manifest.csv",keep_default_na=False)
    views,manifest=build_views(t,data,slots,out)
    counts=validate_slots(slots,manifest,views,dev)
    write_csv(out/"training_view_manifest.csv",manifest)
    labels=manifest.reference_count.to_numpy(dtype=int)>0
    require(int(labels.sum())==1200,"Normal-positive split differs")
    torch.manual_seed(42)
    y=YAMLConfig(str(source/"configs/dfine/dfine_hgnetv2_n_coco.yml"),num_classes=1,
                 eval_spatial_size=[384,384],remap_mscoco_category=False,**t.ablation.model_overrides(False))
    model=y.model
    loaded=t.load_initial_weights(model,coco)
    require(loaded==original["loaded_coco_entries"],"Initialization inventory differs")
    model.to("cuda")
    criterion=y.criterion.to("cuda")
    initial=state_sha(model)
    require(initial=="1ea711f8ad9d92b64378231330c28a65340219dca9e2579b11bbfc7c9e69cc42",
            "Initialized P40 state differs from the registered original-B seed-42 recipe")
    optimizer=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=1e-5),
                dict(params=list(model.encoder.parameters())+list(model.decoder.parameters()),lr=1e-4)],
                weight_decay=1e-4)
    conf=dict(baseline_config={k:cfg[k] for k in expected},seed=42,backgrounds=60,
              data_change="original B weak pore/render recipe on 15 original + 45 additional training backgrounds",
              registered_original_B_sha256=BASE_SHA,reference_prediction_sha256=PRED_SHA,
              initialization_state_sha256=initial,coco_sha256=sha(coco),loaded_coco_entries=loaded,
              source_sha256=cfg["source_tree_sha256"],engine_sha256=cfg["training_code_sha256"],
              manifest_sha256=sha(out/"training_view_manifest.csv"),trainer_sha256=sha(Path(__file__)),
              data_implementation_sha256=sha(KIT/"n60_data.py"),
              training_data_registration_sha256=sha(KIT/"data_registration/summary.json"),training_epochs=60,
              normal_positive_images_per_epoch=1200,normal_blank_images_per_epoch=240,optimizer_updates=10800)
    lock=out/"frozen_config.json"
    if lock.exists():
        require(read(lock)==conf,"Stored training configuration differs")
    else:
        t.write_json(lock,conf)
    summary=out/"summary.json"
    if summary.exists():
        done=read(summary)
        require(done["status"]=="development_complete" and done["trained_epochs"]==60 and
                done["optimizer_updates"]==10800 and done["config_sha256"]==sha(lock) and
                all(done[key]==sha(out/name) for key,name in [("model_sha256","model.pth"),
                    ("prediction_sha256","validation_predictions.npz"),("per_epoch_sha256","per_epoch.csv"),
                    ("manifest_sha256","training_view_manifest.csv"),("background_exposure_sha256","exposure_by_background.csv")]),
                "Inconsistent existing training record")
        print("Existing N60 matched; reusing", summary, flush=True)
        return
    history=[]
    cp=out/"resume.pth"
    if cp.exists():
        s=torch.load(cp,map_location="cpu",weights_only=True)
        require(s["config_sha256"]==sha(lock),"Checkpoint design differs")
        model.load_state_dict(s.pop("model"))
        optimizer.load_state_dict(s.pop("optimizer"))
        torch.set_rng_state(s["cpu_rng"])
        torch.cuda.set_rng_state(s["cuda_rng"])
        history=s["history"]
        require(len(history)<=60 and [r["epoch"] for r in history]==list(range(1,len(history)+1)),
                "Resume epoch history differs")
        del s
    observed=ObservedViews(views)
    background=manifest.workpiece_id.tolist()
    ids=manifest.image_id.tolist()
    for epoch in range(len(history),60):
        observed.indices.clear()
        rec=t.train_epoch(model,criterion,optimizer,observed,42,epoch,"cuda",False)
        indices=observed.indices
        expected_indices=torch.randperm(1440,generator=torch.Generator().manual_seed(42+epoch)).tolist()
        used=Counter(background[i] for i in indices)
        positives=sum(int(labels[i]) for i in indices)
        require(indices==expected_indices and rec["batches"]==180 and used==counts and positives==1200,
                f"Realized budget/order mismatch at epoch {epoch+1}")
        rec.update(normal_positive_images=positives,normal_blank_images=len(indices)-positives,
                   independent_backgrounds=len(used),unique_source_images=len({ids[i] for i in indices}),
                   order_sha256=hashlib.sha256("\n".join(ids[i] for i in indices).encode()).hexdigest())
        history.append(rec)
        t.save_state(cp,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),config_sha256=sha(lock)))
        write_csv(out/"per_epoch.csv",history)
        print(f"N60 epoch {epoch+1}/60; {rec['mean_loss']:.5g}; 60 backgrounds, 1440 views",flush=True)
    write_csv(out/"per_epoch.csv",history)
    write_csv(out/"exposure_by_background.csv",[
        dict(workpiece_id=bid,views_each_epoch=n,epochs=len(history),views_total=n*len(history),
             positive_images=20*len(history),blank_images=4*len(history),retained_from_N15=bid in set(slots.workpiece_id))
        for bid,n in sorted(counts.items())])
    weight=out/"model.pth"
    t.save_state(weight,{k:v.detach().cpu() for k,v in model.state_dict().items()})
    predictions=t.predict(model,y.postprocessor.to("cuda"),list(dev.itertuples()),truth,"cuda")
    require(set(predictions)==set(dev.image_id),"Incomplete development predictions")
    arrays={iid+"__"+name:arr for iid,(box,score) in predictions.items() for name,arr in (("boxes",box),("scores",score))}
    temp=out/"validation_predictions.tmp.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(out/"validation_predictions.npz")
    t.write_json(summary,dict(status="development_complete",seed=42,trained_epochs=len(history),
                 optimizer_updates=sum(r["batches"] for r in history),source_backgrounds=len(counts),
                 model_sha256=sha(weight),weights_path=str(weight),prediction_sha256=sha(out/"validation_predictions.npz"),
                 config_sha256=sha(lock),manifest_sha256=sha(out/"training_view_manifest.csv"),
                 background_exposure_sha256=sha(out/"exposure_by_background.csv"),per_epoch_sha256=sha(out/"per_epoch.csv"),
                 total_positive=sum(r["normal_positive_images"] for r in history),
                 total_blank=sum(r["normal_blank_images"] for r in history)))
    print("TRAINING_COMPLETE",summary,flush=True)


if __name__=="__main__":
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".train.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.root,args.out)
