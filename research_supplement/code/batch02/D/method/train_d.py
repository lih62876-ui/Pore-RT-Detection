"""Train the registered D arm by replacing only the specified C training slots."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parent
DESIGN = KIT / "D_design"
REG = json.loads((KIT / "training_source_lock.json").read_bytes())
COUNTS = dict(views_per_epoch=1440, positive_views=1200, blank_views=240,
              two_pore_views=420, replaced_single_views=66, distinct_replacements=33,
              backgrounds=15)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes((json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    temp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def manifest_hash(manifest):
    return hashlib.sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def verify_files(folder, files):
    for name, digest in files.items():
        require(sha(folder / name) == digest, f"Registered file changed: {folder / name}")


def make_d_views(trainer, original_views, manifest, seed):
    c_hash = manifest_hash(manifest)
    require(c_hash == REG["c_manifest_sha256"][str(seed)], "Live C manifest differs from historical C")
    plan = rows(DESIGN / f"D_view_plan_S{seed}.csv")
    twins = {r["wide_id"]: r for r in rows(DESIGN / "D_training_twins.csv")}
    records, truth = trainer.benchmark.load_data(DESIGN)
    trainer.benchmark.prepare_references(records, truth)
    indexed = {r.image_id: r for r in records.itertuples(index=False)}
    require(len(indexed) == len(twins) == 33 and indexed.keys() == twins.keys(), "Unexpected D training images")
    require(len(original_views) == len(plan) == len(manifest) == 1440, "Incorrect training budget")

    views = list(original_views)
    output = manifest.copy()
    encoded, exposures = {}, Counter()
    for index, (slot, item) in enumerate(zip(manifest.itertuples(index=False), plan, strict=True)):
        require((slot.stream, str(slot.slot), slot.image_id, slot.workpiece_id, str(slot.reference_count)) ==
                tuple(item[key] for key in ("stream", "slot", "original_C_image", "workpiece_id", "reference_count")),
                f"D plan differs from historical C slot {index}")
        changed = item["D_image"] != slot.image_id
        require(item["changed"] == str(int(changed)), f"Inconsistent replacement at slot {index}")
        if not changed:
            continue
        iid = item["D_image"]
        row, twin = indexed[iid], twins[iid]
        require(slot.stream == "extra" and slot.variant == "physics" and slot.reference_count == 1 and
                slot.augmentation_seed == "" and len(truth[iid]) == 1 and
                twin["replaced_source"] == slot.image_id and row.variant == "D_wide" and
                row.split == "train" and row.domain == "demo" and row.workpiece_id == slot.workpiece_id and
                row.workpiece_id == twin["group_id"], f"Unexpected data or labels for {iid}")
        if iid not in encoded:
            encoded[iid] = trainer.encode(row, truth[iid], None)
        views[index] = encoded[iid]
        output.loc[output.index[index], ["image_id", "variant"]] = [iid, row.variant]
        exposures[iid] += 1

    counts = [len(view[1]["boxes"]) for view in views]
    require(counts == list(output.reference_count), "Encoded labels differ from registered slot counts")
    require(len(exposures) == 33 and set(exposures.values()) == {2} and counts.count(0) == 240 and
            counts.count(2) == 420 and sorted(set(output.workpiece_id)) == REG["backgrounds"] and
            set(Counter(output.workpiece_id).values()) == {96}, "D exposure or background allocation changed")
    require(manifest_hash(output) == REG["d_manifest_sha256"][str(seed)], "Final D schedule checksum differs")
    return views, output


def matched_config(seed):
    return dict(REG["seed42_config"], seed=seed, arm="D")


def verify_completed(folder, seed, run_lock):
    report = read(folder / "summary.json")
    require(report["config"] == read(folder / "frozen_config.json") == matched_config(seed) and
            report.get("status") == "development_complete" and report["trained_epochs"] == 60 and
            report["optimizer_updates"] == 10800 and report["counts"] == COUNTS and
            report["manifest_sha256"] == REG["d_manifest_sha256"][str(seed)] and
            read(folder / "D_training_lock.json") == run_lock, "Inconsistent D completion")
    for name, key in (("model.pth", "model_sha256"), ("validation_predictions.npz", "prediction_sha256"),
                      ("training_view_manifest.csv", "manifest_sha256"), ("loss.csv", "loss_sha256"),
                      ("D_training_lock.json", "training_lock_sha256")):
        require(sha(folder / name) == report[key], f"Completed D file differs: {name}")
    return report


def export_predictions(predictions, images, truth, folder):
    import numpy as np

    require(len(images) == len(predictions) == 240 and {r.image_id for r in images} == set(predictions)
            and sum(len(truth[r.image_id]) for r in images) == 420, "Development set changed")
    arrays = {}
    for iid, (box, score) in predictions.items():
        require(box.shape == (len(score), 4) and score.ndim == 1 and np.isfinite(box).all() and
                np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), f"Invalid predictions: {iid}")
        arrays[iid + "__boxes"] = box
        arrays[iid + "__scores"] = score
    target = folder / "validation_predictions.npz"
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(target)
    # Historical trainer writes its final training metadata immediately after this hook.
    # Actual scoring uses the locked centre-based protocol in the panel evaluator.
    return [], {}


class TrainingRecorded(Exception):
    """Leave the legacy entry point after its final summary, before its old IoU-only console display."""


def train(root, out, seed):
    import fcntl

    preflight = out / "preflight/summary.json"
    checked = read(preflight) if preflight.is_file() else {}
    require(checked.get("status") == "passed" and checked.get("n_pairs") == 33 and checked.get("conflicts") == 0,
            "Run the supplied paired input preflight before training")
    legacy_dir = root / "Pore_RT_N15_SimBC384_S42"
    verify_files(legacy_dir, REG["historical_files"])
    verify_files(DESIGN, REG["design_files"])
    s3 = next((p for p in (root / "Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3",
                            root / "Pore_RT_Checkpoint_S3") if (p / "03_Current").is_dir()), None)
    require(s3 is not None, "Missing historical S3 data directory")
    weights = root / "Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth"
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    require(gpu and "," not in gpu, "Expose one assigned P40 with the supplied launcher")
    run_lock = dict(seed=seed, arm="D", design_plan_sha256=sha(DESIGN / f"D_view_plan_S{seed}.csv"),
                    parent_manifest_sha256=REG["c_manifest_sha256"][str(seed)],
                    expected_manifest_sha256=REG["d_manifest_sha256"][str(seed)],
                    source_registration_sha256=sha(KIT / "training_source_lock.json"), wrapper_sha256=sha(Path(__file__)),
                    initialization=str(weights), coco_sha256=REG["seed42_config"]["coco_sha256"],
                    original_C_trainer=str(legacy_dir / "reference/engine/train_ablation.py"),
                    original_N15_data=str(s3 / "03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15"),
                    epoch_order="frozen torch.randperm with seed + zero-based epoch; no replacement within epoch",
                    augmentation_seed=None, study_scoring="one equivalent-radius centre match",
                    counts_per_epoch=COUNTS)
    folder = out / f"S{seed}/D"
    folder.mkdir(parents=True, exist_ok=True)
    config = matched_config(seed)
    with (folder / ".trainer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lockpath = folder / "D_training_lock.json"
        if lockpath.is_file():
            require(read(lockpath) == run_lock, "Existing run has different D data, code or seed")
        else:
            require(not any((folder / name).exists() for name in
                    ("frozen_config.json", "resume.pth", "model.pth", "summary.json")), "Unregistered D run in output")
            write(lockpath, run_lock)
        if (folder / "summary.json").is_file():
            verify_completed(folder, seed, run_lock)
            print(f"S{seed}: reusing verified completed D model", flush=True)
            return
        if (folder / "frozen_config.json").is_file():
            require(read(folder / "frozen_config.json") == config, "D configuration differs from C training setup")
        require(not (folder / "model.pth").is_file() or (folder / "resume.pth").is_file(),
                "Final model present without summary or recoverable final checkpoint")
        sys.path.insert(0, str(legacy_dir))
        import training as legacy
        trainer = legacy.trainer_gpu(gpu)
        historical_training_views = trainer.training_views

        def build_training_views(records, truth, augmented, augmented_truth, arm, training_seed):
            require(arm == "D" and seed == training_seed, "Unregistered D arm or seed")
            views, manifest = historical_training_views(records, truth, augmented, augmented_truth, "C", seed)
            return make_d_views(trainer, views, manifest, seed)

        def write_training_record(path, record):
            if path.name == "frozen_config.json":
                require(record == config, "Installed training environment differs from the frozen C configuration")
                write(path, record)
                return
            require(path == folder / "summary.json" and record["config"] == config and
                    record["status"] == "development_complete" and record["trained_epochs"] == 60 and
                    record["optimizer_updates"] == 10800 and math.isfinite(record["final_mean_loss"]) and
                    record["loaded_coco_entries"] > 0, "D final training budget, initialization or loss differs")
            history = rows(folder / "loss.csv")
            require([int(row["epoch"]) for row in history] == list(range(1, 61)) and
                    all(int(row["batches"]) == 180 and math.isfinite(float(row["mean_loss"])) for row in history),
                    "Incomplete epoch history")
            record.update(seed=seed, counts=COUNTS, prediction_sha256=sha(folder / "validation_predictions.npz"),
                          manifest_sha256=sha(folder / "training_view_manifest.csv"), loss_sha256=sha(folder / "loss.csv"),
                          training_lock_sha256=sha(lockpath), study_scoring=run_lock["study_scoring"],
                          development_images=240)
            write(path, record)
            raise TrainingRecorded()

        trainer.training_views = build_training_views
        trainer.score = export_predictions
        trainer.write_json = write_training_record
        params = argparse.Namespace(out=folder, s3=s3, source_kit=root / "Pore_RT_DFINE_N15_P40_Check",
                                    weights=weights, device="cuda", arm="D", seed=seed, verify=False,
                                    stride8=False, sqrt_quality=False, reuse_model=None, reuse_summary=None)
        try:
            trainer.run(params)
        except TrainingRecorded:
            pass
        verify_completed(folder, seed, run_lock)
        print(f"S{seed}: 60 epochs, 10800 updates; registered {folder / 'model.pth'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 142, 242), required=True)
    args = parser.parse_args()
    train(args.root.resolve(), args.out.resolve(), args.seed)
