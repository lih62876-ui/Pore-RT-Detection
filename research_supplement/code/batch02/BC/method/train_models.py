"""Reuse registered N15/B; train or recover only missing N15/C at 384 px, S142/S242."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import shutil
import tarfile
import zipfile

KIT = Path(__file__).resolve().parent
REG = json.loads((KIT / "training_registry.json").read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    temp = path.with_suffix(".tmp.json")
    temp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    os.replace(temp, path)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_slots(code, seed):
    data = code / "inputs/N15"
    original = {r["image_id"]:r for r in csv_rows(data / "original/records.csv") if r["split"] == "train"}
    augmented = {(r["pair_id"],r["variant"]):r for r in csv_rows(data / "augmented/records.csv")}
    counts = Counter(r["image_id"] for sub in ("strata","augmented")
                     for r in csv_rows(data / sub / "instances.csv"))
    slots = sorted((r for r in csv_rows(code / "round2_spec_v1/view_slots.csv")
                    if r["training_seed"] == str(seed) and r["n_backgrounds"] == "15"),
                   key=lambda r: (r["stream"], int(r["slot"])))
    require(Counter(r["stream"] for r in slots) == {"base_all_arms":720,"extra":720}, "Wrong per-epoch exposure")
    for arm, variant in (("B","paste"),("C","physics")):
        buf = io.StringIO()
        writer = csv.writer(buf,lineterminator="\n")
        writer.writerow("stream slot image_id variant workpiece_id augmentation_seed reference_count".split())
        bgs, positive = Counter(), 0
        for s in slots:
            r = original[s["source_id"]] if s["stream"] == "base_all_arms" else augmented[s["source_id"],variant]
            n = counts[r["image_id"]]
            bgs[r["workpiece_id"]] += 1
            positive += int(n > 0)
            writer.writerow([s["stream"],s["slot"],r["image_id"],r["variant"],r["workpiece_id"],"",n])
        digest = hashlib.sha256(buf.getvalue().encode()).hexdigest()
        require(digest == REG["seeds"][str(seed)][arm]["manifest_sha256"], f"{arm} S{seed}: changed training assignments")
        require(positive == 1200 and sorted(bgs) == REG["backgrounds"] and set(bgs.values()) == {96},
                "Changed background or blank/positive exposure")


def registration(arm, seed, model, pred, source, summary, known_digest=None, weight_verified=True):
    return dict(arm=arm, seed=seed, weights=str(model.resolve()), predictions=str(pred.resolve()),
                model_sha256=known_digest if known_digest else sha(model), prediction_sha256=sha(pred),
                weights_file_verified=weight_verified,
                manifest_sha256=REG["seeds"][str(seed)][arm]["manifest_sha256"],
                summary=str(summary.resolve()) if summary.is_file() else None, source=source)


def registered_files(root, task, arm, seed, legacy, code):
    lock = REG["seeds"][str(seed)][arm]
    model = root / lock["weights"]
    if not (model.is_file() and sha(model) == lock["model_sha256"]):
        candidates=[]
        for directory,names,files in os.walk(root):
            names[:] = [n for n in names if not n.startswith(".") and n not in
                        {"images","labels","inputs","D-FINE","site-packages","chunks"}]
            if "model.pth" in files:
                candidate=Path(directory)/"model.pth"
                if sha(candidate) == lock["model_sha256"]:
                    candidates.append(candidate)
        if candidates:
            model=min(candidates,key=str)
        elif arm != "B":
            raise FileNotFoundError("Missing registered frozen weights at " + str(model))
    weight_verified = model.is_file() and sha(model)==lock["model_sha256"]
    pred = model.parent / "validation_predictions.npz"
    if arm=="B" and not (pred.is_file() and sha(pred) == lock["prediction_sha256"]):
        copy=KIT/"support/B_dev"/f"S{seed}.npz"
        if copy.is_file() and sha(copy)==lock["prediction_sha256"]:
            pred=copy
    if not (pred.is_file() and sha(pred) == lock["prediction_sha256"]):
        # Allow an archival copy without changing the historical model directory.
        dest = task / ("archived_" + arm + "_development.npz")
        if not (dest.is_file() and sha(dest) == lock["prediction_sha256"]):
            first = root / "N15_384_predictions_1203.tar.gz"
            other = root / "Pore_RT_N15_SimBC384_S42_Results/N15_SimBC384_S42_return.tar.gz"
            candidates = [(first, str(Path(lock["weights"]).parent.as_posix()) + "/validation_predictions.npz")] if arm=="B" else []
            if seed == 42:
                candidates += [(p, arm+"/validation_predictions.npz") for p in (other,root/other.name)]
            for path, member in candidates:
                if not path.is_file():
                    continue
                with tarfile.open(path,"r:gz") as archive:
                    if member not in archive.getnames():
                        continue
                    with archive.extractfile(member) as src, dest.with_suffix(".tmp").open("wb") as output:
                        shutil.copyfileobj(src,output)
                require(sha(dest.with_suffix(".tmp")) == lock["prediction_sha256"], "Archive prediction digest mismatch")
                dest.with_suffix(".tmp").replace(dest)
                break
        if dest.is_file() and sha(dest) == lock["prediction_sha256"]:
            pred=dest
        else:
            require(weight_verified,
                    "Neither archived B development predictions nor registered weights are available for S"+str(seed))
            recovered=task/("recovered_"+arm)/lock["model_sha256"]
            recovered.mkdir(parents=True,exist_ok=True)
            pred=recovered/"validation_predictions.npz"
            identity=recovered/"identity.json"
            known=read(identity) if identity.exists() else {}
            if not (pred.is_file() and known.get("prediction_sha256")==sha(pred) and known.get("model_sha256")==sha(model)):
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
                require(gpu and "," not in gpu, "Expected exactly one visible P40")
                cfg=dict(REG["seed42_config"],arm=arm,seed=seed)
                legacy.recover(model,argparse.Namespace(gpu=gpu,root=root),code,code/"inputs/N15",
                               {"config":cfg},pred)
                write(identity,dict(model_sha256=sha(model), prediction_sha256=sha(pred)))
            return registration(arm,seed,model,pred,"development_forward_from_registered_weights",model.parent/"summary.json")
    source = "registered_existing_model" if weight_verified else "registered_predictions_and_historical_model_identity"
    return registration(arm,seed,model,pred,source,model.parent/"summary.json",
                        known_digest=lock["model_sha256"],weight_verified=weight_verified)


def locate(root, target, config, expected_manifest):
    """Return a finished run first, otherwise an eligible interrupted run."""
    complete, interrupted = [], []
    for directory, names, files in os.walk(root):
        names[:] = [n for n in names if not n.startswith(".") and n not in
                    {"images","labels","inputs","D-FINE","__pycache__","site-packages","chunks","archive_cache"}]
        folder = Path(directory)
        cfg = folder/"frozen_config.json"
        if "frozen_config.json" not in files and "summary.json" not in files:
            continue
        try:
            report = read(folder/"summary.json") if "summary.json" in files else {}
            candidate = read(cfg) if cfg.is_file() else report.get("config",{})
        except (ValueError, AttributeError, UnicodeError):
            if folder == target:
                raise
            continue
        if candidate != config:
            require(folder != target, "Unexpected configuration at "+str(target))
            continue
        manifest = folder/"training_view_manifest.csv"
        if not manifest.is_file() or sha(manifest) != expected_manifest:
            require(folder != target or (not report and not manifest.exists() and not (folder/"resume.pth").exists()
                                         and not (folder/"model.pth").exists()), "Different sampling schedule at "+str(folder))
            continue
        if report:
            require(report.get("config")==config and report.get("status")=="development_complete" and
                    report.get("trained_epochs")==60 and report.get("optimizer_updates")==10800,
                    "Inconsistent completion report at "+str(folder))
        if "model.pth" in files:
            digest = sha(folder/"model.pth")
            if report:
                require(digest == report["model_sha256"],"Mismatched final weight at "+str(folder))
            else:
                log = csv_rows(folder/"loss.csv") if "loss.csv" in files else []
                require([int(r["epoch"]) for r in log] == list(range(1,61))
                        and all(int(r["batches"]) == 180 and math.isfinite(float(r["mean_loss"])) for r in log),
                        "Final weights lack their full 60-epoch training record: "+str(folder))
            complete.append((digest,folder,report))
        elif "resume.pth" in files and cfg.is_file():
            interrupted.append(folder)
    if complete:
        # Choose by provenance and path alone, without examining any outcome.
        _,folder,report=min(complete,key=lambda t:(t[1] != target,not bool(t[2]),
                                                   not (t[1]/"validation_predictions.npz").exists(),str(t[1])))
        if len(complete)>1:
            print("Matching completed runs (path, weight SHA):", [(str(p),h) for h,p,_ in complete],
                  "selected",folder,flush=True)
        return folder,report,True
    if interrupted:
        interrupted=sorted(set(interrupted))
        return (target if target in interrupted else interrupted[0]),{},False
    require(not (target/"model.pth").exists() and not (target/"resume.pth").exists(),"Unregistered model at "+str(target))
    return target,{},False


def c_run(root, task, seed, legacy, s3, code):
    import fcntl
    lock = REG["seeds"][str(seed)]["C"]
    config = dict(REG["seed42_config"], arm="C", seed=seed)
    target = task / "training_C"
    folder, report, complete = locate(root,target,config,lock["manifest_sha256"])
    source = "matched_completed_model"
    data = code / "inputs/N15"
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
    require(gpu and "," not in gpu,"Expose one P40 using the supplied launcher")
    if not complete:
        if folder != target:
            # Resume in the new run's directory. Leave any external historical run untouched.
            target.mkdir(parents=True,exist_ok=True)
            for name in ("frozen_config.json","training_view_manifest.csv","resume.pth"):
                with (folder/name).open("rb") as src, (target/(name+".tmp")).open("wb") as dst:
                    shutil.copyfileobj(src,dst)
                os.replace(target/(name+".tmp"),target/name)
        folder = target
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"summary.json").exists():
            require((folder/"resume.pth").is_file(),"Completion record without recoverable model or resume state in "+str(folder))
            # The trainer skips existing summaries. Resume the final checkpoint in a fresh directory.
            restore = task/"restored_C"
            restore.mkdir(exist_ok=True)
            for name in ("frozen_config.json","training_view_manifest.csv","resume.pth"):
                if not (restore/name).exists():
                    shutil.copy2(folder/name,restore/name)
            folder=restore
        trainer = legacy.trainer_gpu(gpu)
        source = "resumed_training" if (folder/"resume.pth").is_file() else "trained_missing_C"
        args = argparse.Namespace(out=folder,s3=s3,source_kit=root/"Pore_RT_DFINE_N15_P40_Check",
                                  weights=root/"Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth",
                                  device="cuda",arm="C",seed=seed,verify=False,stride8=False,
                                  sqrt_quality=False,reuse_model=None,reuse_summary=None)
        print(source, "seed", seed, folder, flush=True)
        with (folder/".run.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            trainer.run(args)
        report=read(folder/"summary.json")
        require(report["config"]==config and report["status"]=="development_complete" and
                report["trained_epochs"]==60 and report["optimizer_updates"]==10800 and
                report["model_sha256"]==sha(folder/"model.pth") and
                sha(folder/"training_view_manifest.csv")==lock["manifest_sha256"], "C training verification failed")
    model=folder/"model.pth"
    pred=folder/"validation_predictions.npz"
    verified=False
    if report and pred.is_file():
        try:
            legacy.validate_archived_prediction(pred,report,code,data)
            verified=True
        except (ValueError, KeyError, IndexError, EOFError, OSError, zipfile.BadZipFile) as exc:
            print("Replaying development predictions from verified final weights:", exc, flush=True)
    if not verified:
        recovered = task/"recovered_development"/sha(model)
        recovered.mkdir(parents=True,exist_ok=True)
        prev=recovered/"identity.json"
        pred=recovered/"validation_predictions.npz"
        cached=read(prev) if prev.is_file() else {}
        if not (pred.is_file() and cached.get("model_sha256")==sha(model) and cached.get("prediction_sha256")==sha(pred)):
            legacy.recover(model,argparse.Namespace(gpu=gpu, root=root),code,data,
                           report or {"config":config},pred)
            write(prev,dict(model_sha256=sha(model),prediction_sha256=sha(pred)))
        source += "_development_forward"
    return registration("C",seed,model,pred,source,folder/"summary.json")


def run(root,out,seed):
    import fcntl
    task=out/f"S{seed}";task.mkdir(parents=True,exist_ok=True)
    ref=root/"Pore_RT_N15_SimBC384_S42"
    for name,digest in REG["historical_files"].items():
        require(sha(ref/name)==digest,"Changed historical training code: "+str(ref/name))
    sys.path.insert(0,str(ref))
    import training as legacy
    s3=next((d for d in (root/"Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3",root/"Pore_RT_Checkpoint_S3")
             if (d/"03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15").is_dir()),None)
    require(s3 is not None,"Missing frozen S3 training inputs")
    code=s3/"03_Current/Pore_RT_S1/work/e2_pilot"
    legacy.verify_inputs(code,code/"inputs/N15")
    verify_slots(code,seed)
    with (task/".model_preparation.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results={"B":registered_files(root,task,"B",seed,legacy,code)}
        results["C"]=(registered_files(root,task,"C",seed,legacy,code) if seed==42 else c_run(root,task,seed,legacy,s3,code))
        write(task/"models.json",results)
        print("Verified frozen model registrations:",task/"models.json",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(42,142,242),required=True)
    args=p.parse_args()
    run(args.root.resolve(),args.out.resolve(),args.seed)
