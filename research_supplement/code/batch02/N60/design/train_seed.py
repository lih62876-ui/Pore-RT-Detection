"""Replicate the registered simulated N60 ordinary-paste B experiment for one seed."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

KIT = Path(__file__).resolve().parent
REFERENCE_KIT = "Pore_RT_N60_B384_S42"
REFERENCE_TRAIN_SHA = "d81e8933b3a246869551c9d423fae19bf67903ce2985803eae1a399acb710774"
MODEL_FILES = {
    "model.pth": "model_sha256",
    "validation_predictions.npz": "prediction_sha256",
    "training_view_manifest.csv": "manifest_sha256",
    "per_epoch.csv": "per_epoch_sha256",
    "exposure_by_background.csv": "background_exposure_sha256",
    "frozen_config.json": "config_sha256",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def reference_training(root):
    kit = root / REFERENCE_KIT
    require(sha(kit / "train_n60.py") == REFERENCE_TRAIN_SHA, "Seed 42 training source changed")
    sys.path.append(str(kit))
    import train_n60
    require(sha(Path(train_n60.__file__)) == REFERENCE_TRAIN_SHA, "Unexpected imported training source")
    return train_n60


def build_model(trainer, yaml_class, source, coco, seed, device):
    # Original B seeds torch before building YAMLConfig; loading COCO preserves
    # the seed-specific new one-class head and its denoising embedding.
    torch.manual_seed(seed)
    config = yaml_class(str(source / "configs/dfine/dfine_hgnetv2_n_coco.yml"),
                        num_classes=1, eval_spatial_size=[384, 384],
                        remap_mscoco_category=False, **trainer.ablation.model_overrides(False))
    model = config.model
    loaded = trainer.load_initial_weights(model, coco)
    model.to(device)
    criterion = config.criterion.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": list(model.encoder.parameters()) + list(model.decoder.parameters()), "lr": 1e-4},
    ], weight_decay=1e-4)
    return model, config, criterion, optimizer, loaded


def sequence_digest(ids, indices):
    return hashlib.sha256("\n".join(ids[i] for i in indices).encode()).hexdigest()


def order(seed, epoch):
    return torch.randperm(1440, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def validate_epochs(rows, seed, ids):
    require(len(rows) <= 60, "Too many epochs in checkpoint")
    for idx, row in enumerate(rows):
        require(row["epoch"] == idx + 1 and row["batches"] == 180
                and row["normal_positive_images"] == 1200 and row["normal_blank_images"] == 240
                and row["independent_backgrounds"] == 60 and row["unique_source_images"] == 1440
                and math.isfinite(row["mean_loss"]) and math.isfinite(row["last_loss"])
                and row["order_sha256"] == sequence_digest(ids, order(seed, idx)),
                f"Invalid training ledger at epoch {idx+1}")


def verify_completed(directory, expected, ids, exposure, prediction_optional=False):
    data = read(directory / "summary.json")
    require(data.get("status") == "development_complete" and data.get("seed") == expected["seed"]
            and data.get("trained_epochs") == 60 and data.get("optimizer_updates") == 10800
            and data.get("total_positive") == 72000 and data.get("total_blank") == 14400
            and data.get("source_backgrounds") == 60, "Unverified seed, completion or exposure totals")
    config = read(directory / "frozen_config.json")
    # Recipe identity covers the initialization, trained seed-specific slots and
    # original B code. Package identity alone does not establish equivalence.
    for key in ("baseline_config", "seed", "backgrounds", "registered_original_B_sha256",
                "initialization_state_sha256", "coco_sha256", "loaded_coco_entries",
                "source_sha256", "engine_sha256", "manifest_sha256",
                "training_data_registration_sha256", "training_epochs", "optimizer_updates"):
        require(config.get(key) == expected[key], f"Different or unverified recipe field {key}")
    for filename, field in MODEL_FILES.items():
        path = directory / filename
        if prediction_optional and filename == "validation_predictions.npz" and not path.exists():
            continue
        require(path.is_file() and data.get(field) == sha(path), f"File/summary mismatch: {path}")
    require(data["manifest_sha256"] == expected["manifest_sha256"], "Wrong N60 seed slot order")
    epochs = pd.read_csv(directory / "per_epoch.csv").to_dict("records")
    require(len(epochs) == 60, "Incomplete epoch ledger")
    validate_epochs(epochs, expected["seed"], ids)
    actual = pd.read_csv(directory / "exposure_by_background.csv").sort_values("workpiece_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, pd.DataFrame(exposure), check_dtype=False)
    return data


def discover(root, out, params, ids, exposure):
    checks = []
    for project in sorted(root.iterdir()):
        if not project.is_dir() or not project.name.lower().startswith(("pore_rt", "n60")):
            continue
        for dirname, dirs, names in os.walk(project):
            d = Path(dirname)
            dirs[:] = [name for name in dirs if not name.startswith(".") and name != "__pycache__"]
            if len(d.relative_to(project).parts) >= 7:
                dirs.clear()
            if d.resolve() == out.resolve() or "summary.json" not in names:
                continue
            try:
                summary = read(d / "summary.json")
                is_named = "n60" in str(d.relative_to(root)).lower()
                if not isinstance(summary, dict):
                    continue
                if not is_named and summary.get("source_backgrounds") != 60:
                    continue
                seed = summary.get("seed", (summary.get("config") or {}).get("seed"))
                if seed != params["seed"] or "model.pth" not in names:
                    continue
                verify_completed(d, params, ids, exposure, prediction_optional=True)
            except (OSError, KeyError, TypeError, ValueError, AssertionError, AttributeError) as exc:
                checks.append({"path": str(d), "matched": False, "reason": str(exc)})
                continue
            checks.append({"path": str(d), "matched": True})
            return d, checks
    return None, checks


def copy_artifact(source, destination):
    if destination.is_file():
        require(sha(source) == sha(destination), f"Conflict while reusing {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        temp = destination.with_suffix(".partial")
        shutil.copyfile(source, temp)
        os.replace(temp, destination)


def predict(trainer, model, config, dev, truth, output):
    predictions = trainer.predict(model, config.postprocessor.to("cuda"), list(dev.itertuples()), truth, "cuda")
    require(set(predictions) == set(dev.image_id), "Development prediction IDs mismatch")
    arrays = {}
    for iid, (boxes, scores) in predictions.items():
        arrays[iid + "__boxes"] = boxes
        arrays[iid + "__scores"] = scores
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, output)


def run(root, out, seed):
    from replica_data import build_views, verify_n15
    previous = reference_training(root)
    files = verify_n15(root, seed)
    original = read(files["summary"])
    cfg = original["config"]
    fields = dict(arm="B", seed=seed, model="D-FINE-N", stride8=False, sqrt_quality=False, epochs=60,
                  views_per_epoch=1440, input_size=384, batch_size=8, optimizer="AdamW",
                  weight_decay=.0001, gradient_clip=.1, head_lr=.0001, backbone_lr=.00001,
                  precision="FP32", checkpoint="final epoch")
    require(all(cfg[k] == v for k, v in fields.items()) and cfg.get("verify_only") is False
            and cfg.get("device") == "cuda" and original["optimizer_updates"] == 10800,
            "N15 baseline recipe differs")
    require(all(version(name) == ver for name, ver in cfg["packages"].items())
            and cfg["cuda"] == torch.version.cuda, "Runtime differs from the registered N15 baseline")
    require(torch.cuda.device_count() == 1 and "P40" in torch.cuda.get_device_name(0), "Expected one selected P40")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    trainer, data, source, yaml_class = previous.load_recipe(root, original)
    coco = root / "Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth"
    require(sha(coco) == trainer.COCO_SHA256 == cfg["coco_sha256"], "COCO initialization differs")
    records, truth, _, _ = trainer.runtime.prepared_inputs(data)
    dev = records[records.split.eq("val")]
    require(len(dev) == 240 and dev.workpiece_id.nunique() == 20, "Unexpected development panel")
    slots = pd.read_csv(files["manifest"], keep_default_na=False)
    with TemporaryDirectory(prefix=".verified_slots_", dir=out) as temporary:
        scratch = Path(temporary)
        views, manifest = build_views(root, seed, trainer, data, slots, scratch)
        copy_artifact(scratch / "training_view_manifest.csv", out / "training_view_manifest.csv")
    counts = previous.validate_slots(slots, manifest, views, dev)
    labels = manifest.reference_count.to_numpy(dtype=int) > 0
    require(int(labels.sum()) == 1200, "Positive exposure mismatch")
    ids = manifest.image_id.tolist()
    backgrounds = manifest.workpiece_id.tolist()
    old_backgrounds = set(slots.workpiece_id)
    exposures = [dict(workpiece_id=bid, views_each_epoch=n, epochs=60, views_total=n * 60,
                      positive_images=20 * 60, blank_images=4 * 60, retained_from_N15=bid in old_backgrounds)
                 for bid, n in sorted(counts.items())]
    model, y, criterion, optimizer, loaded = build_model(trainer, yaml_class, source, coco, seed, "cuda")
    require(loaded == original["loaded_coco_entries"], "COCO transfer inventory mismatch")
    recipe_hash = sha(root / REFERENCE_KIT / "data_registration/summary.json")
    require(recipe_hash == "4d4c7e882e0670b744dfa5b5a297c373cbdd76c3b9bc00f665b965a8ce2b1446",
            "Seed 42 background and donor registration changed")
    params = dict(baseline_config=fields, seed=seed, backgrounds=60,
                  registered_original_B_sha256=sha(files["checkpoint"]), reference_prediction_sha256=sha(files["predictions"]),
                  initialization_state_sha256=previous.state_sha(model), coco_sha256=cfg["coco_sha256"],
                  loaded_coco_entries=loaded, source_sha256=cfg["source_tree_sha256"],
                  engine_sha256=cfg["training_code_sha256"], manifest_sha256=sha(out / "training_view_manifest.csv"),
                  training_data_registration_sha256=recipe_hash, training_epochs=60,
                  normal_positive_images_per_epoch=1200, normal_blank_images_per_epoch=240,
                  optimizer_updates=10800, trainer_sha256=sha(Path(__file__)),
                  reference_trainer_sha256=REFERENCE_TRAIN_SHA, data_implementation_sha256=sha(KIT / "replica_data.py"),
                  registered_n15_seed_manifest_sha256=sha(files["manifest"]), packages=cfg["packages"])
    summary = out / "summary.json"
    lock = out / "frozen_config.json"
    cp = out / "resume.pth"
    predictions = out / "validation_predictions.npz"
    if summary.exists():
        completed = verify_completed(out, params, ids, exposures, prediction_optional=True)
        if not predictions.exists():
            model.load_state_dict(torch.load(out / "model.pth", map_location="cpu", weights_only=True))
            predict(trainer, model, y, dev, truth, predictions)
            completed["prediction_sha256"] = sha(predictions)
            save(summary, completed)
        print("Reused completed training", out, flush=True)
        return
    prior, checks = discover(root, out, params, ids, exposures)
    save(out / "training_inventory.json", {"seed": seed, "candidates": checks,
         "reused": str(prior) if prior else None, "n15_checkpoint": str(files["checkpoint"])})
    if prior:
        done = read(prior / "summary.json")
        for filename in MODEL_FILES:
            if filename != "validation_predictions.npz" or (prior / filename).exists():
                copy_artifact(prior / filename, out / filename)
        if not predictions.exists():
            model.load_state_dict(torch.load(out / "model.pth", map_location="cpu", weights_only=True))
            predict(trainer, model, y, dev, truth, predictions)
        done.update(weights_path=str(out / "model.pth"), reused_from=str(prior), prediction_sha256=sha(predictions))
        save(summary, done)
        verify_completed(out, params, ids, exposures)
        print("Reused matching N60 model", prior, flush=True)
        return
    if lock.exists():
        require(read(lock) == params, f"Conflicting prior training configuration: {lock}")
    else:
        save(lock, params)
    history = []
    if cp.exists():
        state = torch.load(cp, map_location="cpu", weights_only=True)
        require(state["config_sha256"] == sha(lock), "Existing checkpoint belongs to another run")
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        validate_epochs(history, seed, ids)
        del state
    observed = previous.ObservedViews(views)
    for epoch in range(len(history), 60):
        observed.indices.clear()
        row = trainer.train_epoch(model, criterion, optimizer, observed, seed, epoch, "cuda", False)
        indices = observed.indices
        require(indices == order(seed, epoch) and Counter(backgrounds[i] for i in indices) == counts
                and int(labels[indices].sum()) == 1200 and row["batches"] == 180,
                f"Actual budget or slot order differs at epoch {epoch+1}")
        row.update(normal_positive_images=1200, normal_blank_images=240, independent_backgrounds=len(counts),
                   unique_source_images=len({ids[i] for i in indices}), order_sha256=sequence_digest(ids, indices))
        history.append(row)
        trainer.save_state(cp, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                    config_sha256=sha(lock)))
        previous.write_csv(out / "per_epoch.csv", history)
        print(f"N60 S{seed} epoch {epoch+1}/60, mean loss {row['mean_loss']:.5f}", flush=True)
    validate_epochs(history, seed, ids)
    previous.write_csv(out / "per_epoch.csv", history)
    previous.write_csv(out / "exposure_by_background.csv", exposures)
    weight = out / "model.pth"
    trainer.save_state(weight, {name: value.detach().cpu() for name, value in model.state_dict().items()})
    predict(trainer, model, y, dev, truth, predictions)
    done = dict(status="development_complete", seed=seed, trained_epochs=len(history),
                optimizer_updates=sum(row["batches"] for row in history), source_backgrounds=len(counts),
                total_positive=sum(row["normal_positive_images"] for row in history),
                total_blank=sum(row["normal_blank_images"] for row in history), weights_path=str(weight))
    done.update({field: sha(out / filename) for filename, field in MODEL_FILES.items()})
    save(summary, done)
    verify_completed(out, params, ids, exposures)
    print("TRAINING_COMPLETE", summary, flush=True)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(142, 242))
    arguments = parser.parse_args()
    output = arguments.out.resolve()
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".train_seed.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(arguments.root.resolve(), output, arguments.seed)

