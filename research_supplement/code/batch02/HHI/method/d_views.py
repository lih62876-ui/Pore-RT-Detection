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

KIT = Path(__file__).resolve().parent / "train_assets"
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


