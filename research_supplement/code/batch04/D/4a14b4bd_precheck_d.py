"""Check the 33 frozen C/D training twins at the detector input, before fitting."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

KIT = Path(__file__).resolve().parent
E2_SUFFIX = Path("03_Current/Pore_RT_S1/work/e2_pilot")
DESIGN_SHA = {
    "D_training_twins.csv": "5fc0036968ffbd3a14165b1095a2f25a97e06cf130b7dacafc1bc64ec4295528",
    "records.csv": "4a97ffeac47b2b8da18de19d3ef76e43ba9a95b0310a149cc64c7137f727f7e9",
    "instances.csv": "4aca1685db02e5464074aa725862d4d45bb9814d445192e9386842bd71e947a5",
    "D_view_plan_S42.csv": "876fc69d13deb6f3794b45612e4de09161b8b56cfc2329020a3ab9cb94df8a60",
    "D_view_plan_S142.csv": "999047f0aaf366b3459df42e16d12296daa1007cd0a7f991eb047ea96cbe2fc1",
    "D_view_plan_S242.csv": "f3131287609448d7de742b30e73885f8ab91b29815711e92bdb9387210430960",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_plans(design, base_rows, base_truth, wide_rows, wide_truth, twins):
    replacements = {r["wide_id"]: r["replaced_source"] for r in twins}
    base_ids = set(base_rows)
    require(not base_ids.intersection(wide_rows), "Wide IDs overlap base training IDs")
    counts = {}
    for seed in (42, 142, 242):
        plan = read_csv(design / f"D_view_plan_S{seed}.csv")
        require(len({(r["stream"], r["slot"]) for r in plan}) == len(plan) == 1440, f"S{seed}: slot count")
        changed = Counter()
        old = Counter()
        new = Counter()
        for p in plan:
            before, after = p["original_C_image"], p["D_image"]
            source = base_rows[before]
            require(source.split == "train" and source.workpiece_id == p["workpiece_id"], f"Source mismatch: {before}")
            n = len(base_truth[before])
            if before != after:
                target = wide_rows[after]
                require(p["changed"] == "1" and p["stream"] == "extra" and before == replacements[after]
                        and n == 1 and len(wide_truth[after]) == 1
                        and target.split == "train" and target.workpiece_id == source.workpiece_id,
                        f"Non-equivalent slot: {before} -> {after}")
                changed[after] += 1
                m = len(wide_truth[after])
            else:
                require(p["changed"] == "0", f"Unchanged slot marked changed: {before}")
                m = n
            require(m == int(p["reference_count"]), f"Incorrect label count: {after}")
            old[n] += 1
            new[m] += 1
        require(old == new and new[0] == 240 and new[2] == 420 and
                changed == Counter({name: 2 for name in wide_rows}), f"S{seed}: exposure counts changed")
        counts[str(seed)] = {"views": 1440, "blank": new[0], "positive": 1440-new[0], "double": new[2],
                             "wide_substitutions": sum(changed.values()), "training_backgrounds": len({p["workpiece_id"] for p in plan})}
        require(counts[str(seed)]["training_backgrounds"] == 15, "Expected N15 training backgrounds")
    return counts


def check(root, out, e2=None):
    design = KIT / "D_design"
    for name, signature in DESIGN_SHA.items():
        require(digest(design/name) == signature, f"Frozen design differs: {name}")
    ref = root / "Pore_RT_N15_SimBC384_S42/reference"
    if e2 is None:
        s3_relative = ("Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3", "Pore_RT_Checkpoint_S3")
        paths = [root / name / E2_SUFFIX for name in s3_relative]
        e2 = next((path for path in paths if path.is_dir()), paths[0])
    data = e2 / "inputs/N15"
    trainer_path = ref/"engine/train_ablation.py"
    loader_path = ref/"train_resolution.py"
    lock = json.loads((ref/"engine/source_lock.json").read_text(encoding="utf8"))
    require(digest(trainer_path) == "b55057fe62a1473a06689299f8802fe4e54ea8806f5fa566345fe453a439b802"
            and digest(loader_path) == "5e17707f19386119b1b9e9a5f992a37af1a246b377d6d43a9864514024f6b29b",
            "Historical 384 preprocessing or epoch implementation has changed")
    require(digest(e2/"benchmark.py") == lock["benchmark.py"] and
            digest(data/"e2_input_audit.json") == lock["inputs/N15/e2_input_audit.json"], "Unexpected S3 inputs")
    registered = json.loads((data/"e2_input_audit.json").read_text(encoding="utf8"))["expected_sha256"]
    for key in ("augmented/records.csv", "augmented/instances.csv", "original/records.csv", "strata/instances.csv"):
        require(digest(data/key) == registered[key], f"Frozen C data changed: {key}")

    sys.path[:0] = [str(e2), str(ref)]
    import benchmark
    import train_resolution
    trainer = train_resolution.configure_trainer(384)
    trainer.benchmark = benchmark
    torch.set_num_threads(2)
    original, original_truth = benchmark.load_data(data/"original", data/"strata/instances.csv")
    augmented, c_truth = benchmark.load_data(data/"augmented")
    wide, wide_truth = benchmark.load_data(design)
    c_rows = {r.image_id: r for r in augmented.itertuples() if r.variant == "physics"}
    original_rows = {r.image_id: r for r in original.itertuples() if r.split == "train"}
    wide_rows = {r.image_id: r for r in wide.itertuples()}
    twins = read_csv(design/"D_training_twins.csv")
    require(len(twins) == len(wide_rows) == 33 and {t["wide_id"] for t in twins} == set(wide_rows)
            and len({t["matched_C_twin"] for t in twins}) == 33, "Expected 33 registered matched training pairs")
    counts = check_plans(design, {**original_rows, **c_rows}, {**original_truth, **c_truth},
                         wide_rows, wide_truth, twins)
    measured = []
    for pair in twins:
        c_id, d_id = pair["matched_C_twin"], pair["wide_id"]
        c, d = c_rows[c_id], wide_rows[d_id]
        require(c.split == d.split == "train" and c.workpiece_id == d.workpiece_id == pair["group_id"]
                and c.pair_id == d.pair_id and c.parent_image_id == d.parent_image_id and
                c.polarity == d.polarity and c.white_level == d.white_level, f"Unmatched training pair {d_id}")
        key = "augmented/" + c.image_path
        require(digest(data/key) == registered[key] and digest(design/d.image_path) == pair["sha256"],
                f"Image hash mismatch for {d_id}")
        views = [trainer.encode(c, c_truth[c_id], None), trainer.encode(d, wide_truth[d_id], None)]
        inputs, targets = trainer.batch_input(views, torch.device("cpu"))
        require(tuple(inputs.shape) == (2, 3, 384, 384) and torch.isfinite(inputs).all()
                and torch.equal(inputs[:, 0], inputs[:, 1]) and torch.equal(inputs[:, 0], inputs[:, 2])
                and inputs.dtype == torch.float32 and views[0][2] == views[1][2], f"Invalid gray inputs: {d_id}")
        different_targets = not (torch.equal(targets[0]["boxes"], targets[1]["boxes"])
                                 and torch.equal(targets[0]["labels"], targets[1]["labels"]))
        require([len(t["labels"]) for t in targets] == [2, 1] and different_targets, f"Unexpected targets: {d_id}")
        delta = (inputs[0, 0] - inputs[1, 0]).abs().numpy()
        changed = int(np.count_nonzero(delta))
        measured.append(dict(group_id=c.workpiece_id, matched_C_twin=c_id, wide_id=d_id,
                             C_labels=2, D_labels=1, augmentation_seed="None",
                             native_changed_px=int(pair["pair_wide_changed_pixels"]),
                             effective_changed_px=changed, effective_spatial_pixels=384*384,
                             fraction_changed=changed/delta.size, max_abs=float(delta.max()),
                             mean_abs=float(np.mean(delta, dtype=np.float64)),
                             same_input=int(changed == 0), conflicting=int(different_targets and changed == 0),
                             C_input_sha256=hashlib.sha256(inputs[0].contiguous().numpy().tobytes()).hexdigest(),
                             D_input_sha256=hashlib.sha256(inputs[1].contiguous().numpy().tobytes()).hexdigest()))
    out.mkdir(parents=True, exist_ok=True)
    with (out/"pair_input_differences.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=measured[0].keys())
        writer.writeheader()
        writer.writerows(measured)
    conflict_ids = [row["wide_id"] for row in measured if row["conflicting"]]
    pixel_counts = [r["effective_changed_px"] for r in measured]
    summary = dict(status="conflicting_inputs" if conflict_ids else "passed", n_pairs=len(twins),
                   conflicts=len(conflict_ids), conflict_ids=conflict_ids,
                   changed_spatial_px_min_median_max=[min(pixel_counts), float(np.median(pixel_counts)), max(pixel_counts)],
                   max_abs_input_difference_min_max=[min(r["max_abs"] for r in measured), max(r["max_abs"] for r in measured)],
                   preprocessing="historical gray384 trainer.encode -> trainer.batch_input, float32 3x384x384",
                   augmentation="No stochastic pixel augmentation for the C training stream or its D replacements. Encoded inputs are cached. Each epoch randomizes batch order only.",
                   epochs_per_seed=60, steps_per_seed=10800, per_seed_per_epoch=counts, model_forward_or_fit=False,
                   source_hashes={"train_ablation.py": digest(trainer_path), "train_resolution.py": digest(loader_path),
                                  "benchmark.py": digest(e2/"benchmark.py"), **DESIGN_SHA},
                   torch_version=str(torch.__version__))
    temp = out/"summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out/"summary.json")
    print(f"D PREFLIGHT {summary['status']}: {len(twins)} pairs; {len(conflict_ids)} conflicts; "
          f"changed spatial pixels min/median/max={summary['changed_spatial_px_min_median_max']}", flush=True)
    require(not conflict_ids, f"Identical post-transform inputs with different targets: {conflict_ids}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Result root; writes preflight/ below it")
    parser.add_argument("--e2", type=Path, help="Optional explicit frozen S3 e2_pilot path")
    args = parser.parse_args()
    check(args.root.resolve(), args.out.resolve()/"preflight", args.e2)
