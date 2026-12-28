"""Launch one E1 or G model in a subprocess after its single-GPU preflight."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def paths(root):
    choices = [root/"Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3",root/"Pore_RT_Checkpoint_S3"]
    s3 = next((p for p in choices if (p/"03_Current").is_dir()), None)
    if s3 is None:
        raise FileNotFoundError(f"S3 data not found under {root}")
    engine = root/"Pore_RT_N15_SimBC384_S42/reference/engine"
    registry=json.loads((KIT/"training_lock.json").read_bytes())
    if sha(engine/"train_ablation.py")!=registry["original_engine_sha256"]:
        raise ValueError("Unexpected historical training code")
    return s3, root/"Pore_RT_DFINE_N15_P40_Check", root/"Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth", engine


def run(root,out,seed,arm):
    import fcntl
    s3,source,weights,engine=paths(root)
    sys.path.insert(0,str(engine))
    import training_engine as train
    folder=out/arm/f"S{seed}"/arm
    folder.mkdir(parents=True,exist_ok=True)
    pre=json.loads((out/arm/f"S{seed}/preflight/summary.json").read_bytes())
    if pre["status"]!="passed" or pre['device']!='cuda' or pre["seed"]!=seed or pre["arm"]!=arm:
        raise RuntimeError("A passed P40 preflight for this seed and graph is required")
    with (folder/".run.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train.run(argparse.Namespace(s3=s3,source_kit=source,weights=weights,out=folder,arm=arm,
                  device="cuda",seed=seed,verify=False,reuse_model=None,reuse_summary=None,
                  sqrt_quality=False,stride8=False))
        summary=json.loads((folder/"summary.json").read_bytes())
        if summary['trained_epochs']!=60 or summary['optimizer_updates']!=10800:
            raise ValueError("Incomplete experiment")
        for name,key in (("model.pth","model_sha256"),("best.pth","best_sha256"),("validation_predictions.npz","prediction_sha256"),("training_view_manifest.csv","manifest_sha256")):
            if sha(folder/name)!=summary[key]:
                raise ValueError("Existing model file differs: "+name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True,choices=[42,142,242])
    p.add_argument("--arm", required=True, choices=["E1","G"])
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve(),a.seed,a.arm)
