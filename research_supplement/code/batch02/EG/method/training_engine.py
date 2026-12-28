"""D-FINE-N comparison on the frozen N15 simulation development data."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from arm_models import install, make_optimizer
import epoch_pair
import center_dataset
import ablation_core as ablation
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.ops import box_convert

ROOT = Path(ablation.__file__).resolve().parent
KIT = Path(__file__).resolve().parent
COMMIT = "956d1709314c2c6a4df6f34de232054578a7449f"
COCO_SHA256 = "41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c"
SIZE = 384
SCALE = 3
BATCH = 8
EPOCHS = 60
BUDGETS = (1.0,)
PRIMARY_IOU = ablation.IOU
DENOMINATORS = dict(films=240, gt=420, weak_gt=104, pairs=80, groups=120)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_state(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def restore_training_state(state, model, optimizer, device):
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"],device=device)


def save_training_state(path, model, optimizer, device, history, best_loss, best_epoch, best_model, initialized, fresh):
    save_state(path, dict(best_loss=best_loss, best_epoch=best_epoch, best_model=best_model,
                          model=model.state_dict(), optimizer=optimizer.state_dict(),history=history,
                          cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                          loaded_coco_entries=initialized,fresh=fresh))


def encode(row, refs, augmentation_seed=None):
    image, roi, polarity, white = benchmark.pixels(row)
    h, w = image.shape
    if (h, w) not in ((96, 96), (128, 128)) or white != 255 or not roi.all():
        raise ValueError(f"Unexpected N15 image geometry, range or ROI: {row.image_id}")

    if augmentation_seed is not None:
        rng = np.random.default_rng(augmentation_seed)
        image = gaussian_filter(image, rng.uniform(0.05, 0.65))
        amplitude = rng.uniform(0, 0.0035)
        image = np.clip(image + rng.normal(0, amplitude, image.shape), 0, 1)
    if polarity == -1:
        image = 1 - image
    gray_8bit = Image.fromarray(np.rint(image * 255).astype(np.uint8))
    gray = np.asarray(gray_8bit.resize((w * SCALE, h * SCALE), Image.Resampling.BILINEAR), np.float32) / 255
    gray = np.clip(gray - np.median(gray) + 0.5, 0, 1)

    pad = (SIZE - h * SCALE) // 2
    canvas = np.full((SIZE, SIZE), 0.5, dtype=np.float32)
    canvas[pad:pad+h*SCALE, pad:pad+w*SCALE] = gray
    raw = torch.tensor(refs[benchmark.BOX].to_numpy(dtype=np.float32))
    if (raw < 0).any() or (raw > h).any() or (raw[:, 2:] <= raw[:, :2]).any():
        raise ValueError(f"Unexpected reference box geometry: {row.image_id}")
    boxes = box_convert((raw * SCALE + pad) / SIZE, "xyxy", "cxcywh")
    if not torch.allclose((box_convert(boxes, "cxcywh", "xyxy") * SIZE - pad) / SCALE,
                          raw, rtol=0, atol=1e-5):
        raise ValueError(f"Box round trip failed: {row.image_id}")
    return torch.from_numpy(canvas), dict(labels=torch.zeros(len(boxes), dtype=torch.long), boxes=boxes), (h, pad)


def training_views(records, truth, augmented, augmented_truth, arm, seed):
    slots = runtime.checked_slots(15, seed)
    original = {row.image_id: row for row in records[records.split.eq("train")].itertuples()}
    generated = {(row.pair_id, row.variant): row for row in augmented.itertuples()}
    mapped = []
    for stream in ("base_all_arms", "extra"):
        for slot in slots[slots.stream.eq(stream)].sort_values("slot").itertuples():
            aug_seed = None
            if stream == "base_all_arms":
                row = original[slot.source_id]
                labels = truth[row.image_id]
            elif arm == "A":
                row = original[slot.A_source_id]
                labels = truth[row.image_id]
                aug_seed = int(slot.A_augmentation_seed)
            else:
                row = generated[(slot.source_id, {"B": "paste", "C": "physics"}[arm])]
                labels = augmented_truth[row.image_id]
            mapped.append((stream, slot.slot, row, labels, aug_seed))

    cache = {}
    views, manifest = [], []
    for stream, slot, row, labels, aug_seed in mapped:
        key = (row.image_id, aug_seed)
        if key not in cache:
            cache[key] = encode(row, labels, aug_seed)
        views.append(cache[key])
        manifest.append(dict(stream=stream, slot=slot, image_id=row.image_id, variant=row.variant,
                             workpiece_id=row.workpiece_id, augmentation_seed="" if aug_seed is None else aug_seed,
                             reference_count=len(labels)))
    return views, pd.DataFrame(manifest)


def load_initial_weights(model, weights):
    state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    rebuilt = {"decoder.denoising_class_embed.weight", "decoder.anchors", "decoder.valid_mask"}
    expected_missing = {name for name in model.state_dict() if "score_head." in name or name in rebuilt}
    kept = {name: param for name, param in state.items() if name not in expected_missing}
    report = model.load_state_dict(kept, strict=False)
    if set(report.missing_keys) != expected_missing or report.unexpected_keys:
        raise ValueError(f"Incompatible COCO weights: {report}")
    return len(kept)


def batch_input(views, device):
    images = torch.stack([view[0] for view in views]).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
    targets = [{name: value.to(device) for name, value in view[1].items()} for view in views]
    return images, targets


def predict(model, processor, rows, truth, device):
    predictions = {}
    model.eval()
    processor.eval()
    with torch.inference_mode():
        for offset in range(0, len(rows), BATCH):
            subset = rows[offset:offset+BATCH]
            views = [encode(row, truth[row.image_id]) for row in subset]
            images = torch.stack([view[0] for view in views]).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            sizes = torch.full((len(subset), 2), SIZE, device=device)
            outputs = processor(model(images), sizes)
            for row, (_, _, (extent, pad)), output in zip(subset, views, outputs, strict=True):
                boxes = (output["boxes"].cpu().numpy() - pad) / SCALE
                scores = output["scores"].cpu().numpy()
                if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                    raise FloatingPointError(f"Nonfinite predictions: {row.image_id}")
                center = (boxes[:, :2] + boxes[:, 2:]) / 2
                inside = ((center >= 0) & (center < extent)).all(1)
                boxes = boxes.clip(0, extent)
                keep = inside & (boxes[:, 2:] > boxes[:, :2]).all(1)
                predictions[row.image_id] = boxes[keep], scores[keep]
            if (offset + len(subset)) % 80 == 0:
                print(f"Development inference {offset+len(subset)}/{len(rows)}", flush=True)
    return predictions


def run(args):
    global benchmark, runtime, e2
    code = args.s3 / "03_Current/Pore_RT_S1/work/e2_pilot"
    data = code / "inputs/N15"
    if not code.is_dir():
        raise FileNotFoundError(f"S3 experiment code not found: {code}")
    sys.path.insert(0, str(code))
    import benchmark
    import round2_runtime as runtime
    import e2_pilot as e2

    with (ROOT / "source_lock.json").open() as stream:
        registered = json.load(stream)
    for relpath, digest in registered.items():
        if sha(code / relpath) != digest:
            raise ValueError(f"Frozen S3 file changed: {relpath}")
    audit = json.loads((data / "e2_input_audit.json").read_text())
    for relpath, digest in audit["expected_sha256"].items():
        if sha(data / relpath) != digest:
            raise ValueError(f"Frozen N15 input changed: {relpath}")
    if (args.source_kit / "SOURCE_COMMIT.txt").read_text().strip() != COMMIT:
        raise ValueError("Unexpected D-FINE source commit")
    source = args.source_kit / "D-FINE"
    files = sorted(path for folder in ("src", "configs")
                   for path in (source / folder).rglob("*")
                   if path.is_file() and path.suffix in (".py", ".yml", ".yaml"))
    source_digest = hashlib.sha256()
    for path in files:
        source_digest.update(f"{path.relative_to(source).as_posix()} {sha(path)}\n".encode())
    if source_digest.hexdigest() != (ROOT / "dfine_source.sha256").read_text().strip():
        raise ValueError("D-FINE code/configuration does not match the verified P40 kit")
    if sha(args.weights) != COCO_SHA256:
        raise ValueError("D-FINE-N COCO weight checksum differs")
    sys.path.insert(0, str(source))
    from src.core import YAMLConfig

    torch.set_num_threads(2 if args.device == "cuda" else 8)
    if args.device == "cuda":
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (6, 1):
            raise RuntimeError("Expected one visible P40, selected by the launcher")
        if "P40" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Selected GPU is not a Tesla P40")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    records, truth, augmented, augmented_truth = runtime.prepared_inputs(data)
    if set(records.domain) != {"demo"} or set(augmented.domain) != {"demo"}:
        raise ValueError("Expected synthetic development data")
    if records.groupby("film_id").split.nunique().gt(1).any():
        raise ValueError("Split leakage by film")
    benchmark.prepare_references(augmented, augmented_truth)
    views, manifest = training_views(records, truth, augmented, augmented_truth, "B", args.seed)
    val = list(records[records.split.eq("val")].itertuples())
    if len(views) != 1440 or len(val) != DENOMINATORS["films"]:
        raise ValueError("Unexpected training budget or development split size")

    lock = json.loads((KIT / "training_lock.json").read_text())
    mhash = hashlib.sha256(manifest.to_csv(index=False,lineterminator="\n").encode()).hexdigest()
    if mhash != lock["B_manifest_sha256"][str(args.seed)]:
        raise ValueError("Training exposure sequence differs from B")
    positives = int((manifest.reference_count > 0).sum())
    if (positives, len(views)-positives, manifest.workpiece_id.nunique()) != (1200,240,15):
        raise ValueError("Changed positive/blank/background exposure")
    donor_records = json.loads((data/"donor_provenance.json").read_text())
    donor_ids = sorted({donor["image_id"] for record in donor_records for donor in record["B_donors"]})
    if len(donor_ids)!=15 or not set(donor_ids)<=set(records.loc[records.split.eq("train"),"image_id"]):
        raise ValueError("Historical training donor pool differs")
    options = dict(kernels=[3,5,7], epsilon=1e-4, clamp=5., channels=64, hidden=16, alpha_init=.1,
                   gate="64 to 1 sigmoid 1x1", diagnostic_batches=[1,30,60,90,120,150,180]) if args.arm=="E1" else dict(
                   feature_stride=4, channels=[64,32,1], groups=8, final_bias=-2.19, inference_head=False,
                   center_source="cx_px/cy_px/radius_px in frozen original strata and paste instances",
                   geometry="full original image; 3x bilinear then symmetric constant padding; no crop/flip in B",
                   centers="((native_xy + 0.5)*3 + pad)/4 - 0.5; nearest cell floor(v+0.5)",
                   sigma="min(clip(r_feature/3,0.5,2), positive nearest distance/3); radius width if coincident",
                   target="per-pixel max Gaussian, occupied cells equal 1; coincident centers retained in audit",
                   focal_alpha=2, focal_beta=4, lambda_center=.1,
                   normalization="per image both focal sums / effective positive peak count; empty images divide negative sum by pixel count; mean across images",
                   grad_probe="first shuffled batch per epoch; norms and cosine on trainable stage0 parameters before clipping")
    config = dict(arm_data="B", arm=args.arm, architecture="D-FINE-N + "+args.arm, insertion="backbone.stages.0",
                  architecture_options=options, train_image_counts=dict(positive=1200,blank=240,backgrounds=15,donors=15),
                  source_files={n:sha(KIT/n) for n in ("arm_models.py","geometry.py","center_dataset.py","epoch_pair.py","mlce.py")},
                  best_rule="lowest epoch total training mean loss; earliest tie",training_manifest_sha256=mhash,
                  pair_scoring="frozen one-to-one center distance",model="D-FINE-N",comparison="B/E/E1/G",
                  stride8=args.stride8, sqrt_quality=args.sqrt_quality,
                  reused_model_sha256=sha(args.reuse_model) if args.reuse_model else None,
                  ablation_code_sha256=sha(Path(ablation.__file__)), 
                  seed=args.seed, precision="FP32", epochs=EPOCHS, batch_size=BATCH,
                  views_per_epoch=len(views), optimizer="AdamW", backbone_lr=1e-5, head_lr=1e-4,
                  weight_decay=1e-4, gradient_clip=0.1, checkpoint="final epoch", input_size=SIZE,
                  threshold_rule="20 actual FP on 20 development blanks", verify_only=args.verify,
                  device=args.device, cuda=torch.version.cuda, source_commit=COMMIT,
                  source_tree_sha256=source_digest.hexdigest(), coco_sha256=COCO_SHA256,
                  s3_source_lock_sha256=sha(ROOT / "source_lock.json"),
                  training_code_sha256=sha(Path(__file__)),
                  packages={name: importlib.metadata.version(name)
                            for name in ("torch", "torchvision", "numpy", "pandas", "scipy", "Pillow", "scikit-learn")})
    for field, value in lock["B_shared_training_config"].items():
        if config.get(field) != value:
            raise ValueError(f"Historical B configuration mismatch at {field}: {config.get(field)} vs {value}")
    frozen = args.out / "frozen_config.json"
    if frozen.exists():
        if config != json.loads(frozen.read_text()):
            raise ValueError("Run configuration changed. Preserve this result directory and use a different one.")
    else:
        write_json(frozen, config)
    write_json(args.out/"training_donors.json", dict(ids=donor_ids, source_sha256=sha(data/"donor_provenance.json")))
    summary_path = args.out / "summary.json"
    if summary_path.exists():
        print(f"Run already complete. Report: {summary_path}", flush=True)
        return

    manifest.to_csv(args.out / "training_view_manifest.csv", index=False)
    print(f"N15/{args.arm}, seed {args.seed}: {len(views)} train views, {len(val)} development images", flush=True)

    yml = YAMLConfig(str(source / "configs/dfine/dfine_hgnetv2_n_coco.yml"),
                     num_classes=1, eval_spatial_size=[SIZE, SIZE], remap_mscoco_category=False,
                     **ablation.model_overrides(args.stride8))
    model = yml.model
    initialized = None
    fresh = []
    checkpoint = args.out / "resume.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.is_file() else None
    if state is None:
        if args.stride8:
            initialized, fresh = ablation.load_stride8_weights(model, args.weights)
        else:
            initialized = load_initial_weights(model, args.weights)
    else:
        install(model,args.arm,args.seed)
        initialized = state["loaded_coco_entries"]
    if state is None:
        install(model,args.arm,args.seed)
    model.to(device)
    criterion = yml.criterion.to(device)
    if args.sqrt_quality:
        ablation.enable_sqrt_quality(criterion)
    optimizer = make_optimizer(model)
    module = model.backbone.mlce if args.arm=="E1" else model.pcas
    group = optimizer.param_groups[0 if args.arm=="E1" else 1]
    if not {id(p) for p in module.parameters()} <= {id(p) for p in group["params"]} or not all(p.requires_grad for p in module.parameters()):
        raise RuntimeError("New parameters absent from intended optimizer group or frozen")
    heatmaps = center_dataset.prepare(views,manifest,truth,augmented_truth,args.out) if args.arm=="G" else None
    history = []
    best_loss, best_epoch, best_model = float("inf"), 0, None
    if state is not None:
        restore_training_state(state,model,optimizer,device)
        history = state["history"]
        best_loss, best_epoch, best_model = state["best_loss"],state["best_epoch"],state["best_model"]
        fresh = state.get("fresh", [])
        del state
        print(f"Resuming after epoch {len(history)}", flush=True)
    for epoch in range(len(history), 1 if args.verify else EPOCHS):
        history.append(epoch_pair.train_epoch(sys.modules[__name__],model,criterion,optimizer,views,args.seed,epoch,device,args.arm,heatmaps))
        if history[-1]["mean_loss"] < best_loss:
            best_loss, best_epoch = history[-1]["mean_loss"], epoch+1
            best_model = {key:p.detach().cpu().clone() for key,p in model.state_dict().items()}
        save_training_state(checkpoint,model,optimizer,device,history,best_loss,best_epoch,best_model,initialized,fresh)
        print(f"Epoch {epoch+1} saved, mean loss={history[-1]['mean_loss']:.4f}", flush=True)
    pd.DataFrame(history).to_csv(args.out / "loss.csv", index=False)
    if args.arm=="E1":
        pd.DataFrame([dict(epoch=0,alpha=.1,gate_weight_norm=0.,gate_bias=0.)]+history).to_csv(args.out/"alpha_history.csv",index=False)
    else:
        pd.DataFrame(history).to_csv(args.out/"center_history.csv",index=False)
    save_state(args.out/"best.pth", best_model)
    weights_path = args.out / "model.pth"
    save_state(weights_path, {name: param.detach().cpu() for name, param in model.state_dict().items()})
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    trained_epochs = len(history)
    optimizer_updates = sum(row["batches"] for row in history)
    final_loss = history[-1]["mean_loss"]

    predictions = predict(model, yml.postprocessor.to(device), val, truth, device)
    if len(predictions)!=240 or sum(len(truth[r.image_id]) for r in val)!=420 or optimizer_updates!=10800:
        raise ValueError("Incomplete final run")
    arrays = {iid+"__"+name:arr for iid,pred in predictions.items() for name,arr in zip(("boxes","scores"),pred,strict=True)}
    target = args.out/"validation_predictions.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(target)
    write_json(summary_path, dict(status="development_complete",seed=args.seed,config=config,model_sha256=sha(weights_path),
        prediction_sha256=sha(target),best_epoch=best_epoch,best_train_mean_loss=best_loss,best_sha256=sha(args.out/"best.pth"),
        trained_epochs=trained_epochs,optimizer_updates=optimizer_updates,loaded_coco_entries=initialized,manifest_sha256=mhash,
        final_mean_loss=final_loss,weights=str(weights_path),best_weights=str(args.out/"best.pth"),main_checkpoint="final epoch"))
    print(args.arm, "final model saved",weights_path,flush=True)
