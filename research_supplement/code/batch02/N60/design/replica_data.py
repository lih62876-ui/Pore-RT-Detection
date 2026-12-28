"""Reuse the exact S42 N60 image bank; assign its four scenes per anchor to the paired N15 seed's slots."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


REGISTER = Path(__file__).resolve().parent / "data_registration"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registration():
    return json.loads((REGISTER / "registration.json").read_bytes())


def verify_n15(root, seed):
    """Verify N15 model, predictions, historical summary and manifest before reusing a checkpoint."""
    seedlock = registration()["seeds"][str(seed)]
    folder = Path(root) / seedlock["relative_run"]
    names = dict(checkpoint="model.pth", predictions="validation_predictions.npz",
                 manifest="training_view_manifest.csv", summary="summary.json")
    paths = {key: folder / name for key, name in names.items()}
    for key, path in paths.items():
        require(digest(path) == seedlock[key], f"S{seed}: registered N15 {key} differs: {path}")
    return paths


def load_manifest(path):
    frame = pd.read_csv(path, keep_default_na=False, dtype={"augmentation_seed": str})
    return frame


def manifest_digest(frame):
    return sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def verify_bank(root, seed):
    reg = registration()
    old = Path(root) / "Pore_RT_N60_B384_S42"
    for relative, expected in reg["old_kit_files"].items():
        require(digest(old / relative) == expected, f"Changed S42 input or source: {relative}")
    oldlock = json.loads((old / "data_registration" / "summary.json").read_bytes())
    for name, expected in oldlock["inputs"].items():
        require(digest(old / "data_registration" / name) == expected, f"Changed frozen training bank: {name}")
    train, dev, confirm = (set(reg[key]) for key in
                           ("train_background_ids", "development_background_ids", "confirmation_background_ids"))
    require((len(train), len(dev), len(confirm), len(train | dev | confirm)) == (60, 20, 40, 120),
            "Background partition changed")
    require(oldlock["donors"] == reg["donors"] and len(set(reg["donors"])) == 15,
            "Simulated paste donor pool changed")
    sched = REGISTER / f"n60_slots_S{seed}.csv"
    require(digest(sched) == reg["seeds"][str(seed)]["n60_manifest"], f"Changed S{seed} schedule")
    return old, sched


def ordered_positions(n15, bank, seed_schedule, scenes):
    """Validate each seed's original anchor/label and its occurrence-to-background mapping."""
    metadata = scenes.set_index("image_id", verify_integrity=True)
    require(len(bank) == len(n15) == len(seed_schedule) == 1440, "Wrong training view budget")
    require(set(seed_schedule.image_id) == set(bank.image_id) == set(metadata.index)
            and len(set(bank.image_id)) == 1440, "Scene bank is not identical to S42")
    for column in ["stream", "slot", "reference_count", "variant", "augmentation_seed"]:
        require(n15[column].tolist() == seed_schedule[column].tolist(), f"Paired N15 slots differ in {column}")
    ordered = metadata.loc[seed_schedule.image_id]
    require(ordered.anchor_image_id.tolist() == n15.image_id.tolist()
            and ordered.parent_group_id.tolist() == n15.workpiece_id.tolist()
            and ordered.workpiece_id.tolist() == seed_schedule.workpiece_id.tolist(),
            "Wrong paired background or anchor")
    require(ordered.replica.astype(int).tolist() == n15.groupby("image_id").cumcount().tolist(),
            "Anchor-to-background substitution differs from S42")
    require(set(Counter(n15.image_id).values()) == {4}
            and set(Counter(seed_schedule.workpiece_id).values()) == {24}
            and set(Counter(seed_schedule.loc[seed_schedule.reference_count.gt(0), "workpiece_id"]).values()) == {20},
            "Incorrect exposure budget")
    index = pd.Series(range(len(bank)), index=bank.image_id)
    return index.loc[seed_schedule.image_id].tolist()


def build_views(root, seed, trainer, data, baseline_manifest, out):
    """Return (encoded_views, seed_manifest) for the old trainer and write its realized ordered manifest."""
    old, schedule_path = verify_bank(root, seed)
    if isinstance(baseline_manifest, (str, Path)):
        baseline_manifest = load_manifest(baseline_manifest)
    reg = registration()
    require(manifest_digest(baseline_manifest) == reg["seeds"][str(seed)]["manifest"],
            f"Wrong N15 control slots for S{seed}")
    seed_schedule = load_manifest(schedule_path)
    template = load_manifest(REGISTER / "n15_slots_S42.csv")
    require(manifest_digest(template) == reg["seeds"]["42"]["manifest"], "S42 anchor slots changed")
    spec = importlib.util.spec_from_file_location("frozen_n60_data", old / "n60_data.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".s42_bank_", dir=out) as tmp:
        bank_views, bank = original.build_views(trainer, data, template, Path(tmp))
    scenes = pd.read_csv(old / "data_registration/scenes.csv", keep_default_na=False)
    positions = ordered_positions(baseline_manifest, bank, seed_schedule, scenes)
    seed_schedule.to_csv(out / "training_view_manifest.csv", index=False, lineterminator="\n")
    require(digest(out / "training_view_manifest.csv") == reg["seeds"][str(seed)]["n60_manifest"],
            "Encoded manifest no longer matches the registered schedule")
    return [bank_views[i] for i in positions], seed_schedule
