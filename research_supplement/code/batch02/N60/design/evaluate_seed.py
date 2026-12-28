"""Paired N15/N60 localization on the registered development and confirmation cohorts."""
import argparse
import hashlib
import importlib.util
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent
ARMS = ("N15", "N60")
STAGES = ("development", "confirmation")
TABLES = ("per_pore.csv", "near_pairs.csv", "blank_fp.csv")
S42_ENGINE = "09644bf662346b9f69c4a4905422af9a395100e07f3a56d2b8ace8ad8cc5dc9c"
S42_BUNDLE = "635a0c923a0d26cbb7910c134388383638e8c456e7483dbd3a4f5f91aeb42a7c"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def engine(root):
    path = root / "Pore_RT_N60_B384_S42/evaluate_n60.py"
    require(sha(path) == S42_ENGINE, f"Seed 42 evaluator changed: {path}")
    spec = importlib.util.spec_from_file_location("registered_s42_evaluator", path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    prior = root / previous.OLD
    for name, digest in previous.ENGINE.items():
        require(sha(prior / name) == digest, f"Scoring implementation changed: {name}")
    sys.path.insert(0, str(prior))
    import evaluate_hard
    return previous, evaluate_hard


def split_pairs(previous, summary, folder, count_per_spacing):
    pairs = previous.read_csv(folder / "near_pairs.csv")
    require(len({row["image_id"] for row in pairs}) == 2 * count_per_spacing,
            "Incomplete set of near-pair images")
    for spacing in ("pair055", "pair085"):
        group = [r for r in pairs if r["scene"] == spacing]
        require(len(group) == count_per_spacing, f"Unexpected {spacing} denominator")
        changes = {state: [] for state in ("gained", "lost", "both", "neither")}
        for row in group:
            retained = {}
            for arm in ARMS:
                retained[arm] = row[arm + "_both"] == "True"
                ranks = row[arm + "_ranks"].split(",")
                require(len(ranks) == 2 and (all(ranks) == retained[arm]) and
                        (not retained[arm] or ranks[0] != ranks[1]), "Non-independent pair match")
            state = previous.label(retained["N15"], retained["N60"])
            require(state == row["change"], "Inconsistent per-pair change")
            changes[state].append({"id": row["image_id"], "background": row["workpiece_id"]})
        for arm, exclusive in (("N15", "lost"), ("N60", "gained")):
            metrics = summary["metrics"][arm]
            metrics[spacing + "_hits"] = len(changes[exclusive]) + len(changes["both"])
            metrics[spacing + "_total"] = len(group)
        summary["changes"][spacing] = changes
    for metrics in summary["metrics"].values():
        require(metrics["near_pair_hits"] == metrics["pair055_hits"] + metrics["pair085_hits"],
                "Near-pair subtotal mismatch")


def seed42(previous, out, archive, reference):
    """Recover the published rows byte-for-byte; derive only the two spacing subtotals."""
    fallback = KIT / "evaluation/seed42_tables.zip"
    if archive is not None:
        require(sha(archive) == S42_BUNDLE, f"Unexpected seed 42 return archive: {archive}")
        source = tarfile.open(archive, "r:gz")
        fetch = lambda member: source.extractfile(member).read()
    else:
        source = zipfile.ZipFile(fallback)
        fetch = source.read
    with source:
        for stage in STAGES:
            folder = out / stage
            folder.mkdir(parents=True, exist_ok=True)
            original = None
            for name in ("summary.json", *TABLES):
                member = f"{stage}/{name}"
                data = fetch(member)
                digest = hashlib.sha256(data).hexdigest()
                require(digest == reference["seed42_member_sha256"][member],
                        f"Seed 42 archived file changed: {member}")
                if name == "summary.json":
                    original = json.loads(data)
                else:
                    (folder / name).write_bytes(data)
            split_pairs(previous, original, folder, 20 if stage == "development" else 40)
            original.update(seed=42, reused_archive_sha256=S42_BUNDLE)
            if stage == "confirmation":
                development = read(out / "development/summary.json")
                require(original["thresholds"] == development["thresholds"], "Archived threshold drift")
                original["original_development_sha256"] = original["development_sha256"]
                original["development_sha256"] = sha(out / "development/summary.json")
            previous.write(folder / "summary.json", original)


def registrations(seed, dirs, reference):
    weights = {arm: dirs[arm] / "model.pth" for arm in ARMS}
    pred_files = {arm: dirs[arm] / "validation_predictions.npz" for arm in ARMS}
    wh = {arm: sha(path) for arm, path in weights.items()}
    ph = {arm: sha(path) for arm, path in pred_files.items()}
    n15, n60 = (read(dirs[arm] / "summary.json") for arm in ARMS)
    cfg = n15["config"]
    require(cfg["seed"] == seed and cfg["arm"] == "B" and cfg["input_size"] == 384 and
            not cfg["stride8"] and not cfg["sqrt_quality"] and n15["trained_epochs"] == 60 and
            n15["model_sha256"] == wh["N15"] == reference["model_sha256"] and
            ph["N15"] == reference["prediction_sha256"], "N15 checkpoint or prediction identity mismatch")
    require(n60["seed"] == seed and n60["trained_epochs"] == 60 and n60["optimizer_updates"] == 10800
            and n60["model_sha256"] == wh["N60"] and n60["prediction_sha256"] == ph["N60"],
            "N60 checkpoint or prediction identity mismatch")
    return weights, pred_files, wh, ph


def confirmation_predictions(previous, root, conf, weights, common):
    """A single cached inference per model on the fixed, already seen confirmation cohort."""
    weights_sha, seed = common["weight_sha256"], common["seed"]
    confirmation = previous.cohort(root, confirm=True)
    predictions = {}
    predict = None
    for arm in ARMS:
        path = conf / f"{arm}_predictions.npz"
        side = conf / f"{arm}_identity.json"
        identity = dict(weight_sha256=weights_sha[arm], cohort_sha256=previous.CLOCK,
                        evaluator_sha256=S42_ENGINE, seed=seed, arm=arm)
        if side.exists():
            reg = read(side)
            require(reg["identity"] == identity and sha(path) == reg["prediction_sha256"],
                    f"Cached confirmation predictions differ: {path}")
        else:
            if predict is None:
                predict = previous.new_inference(root, confirmation)
            arrays = predict(weights[arm])
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **arrays)
            temp.replace(path)
            previous.write(side, dict(identity=identity, prediction_sha256=sha(path)))
            del arrays
        predictions[arm] = previous.load_pred(path, confirmation)
    return confirmation, predictions


def sensitivity(previous, ev, folder, co, preds, plans, count_per_spacing):
    points = {}
    for name, plan in plans.items():
        dest = folder / name
        dest.mkdir(exist_ok=True)
        thresholds = {arm: point["threshold"] for arm, point in plan.items()}
        result = previous.compare(ev, co, preds, thresholds, dest)
        split_pairs(previous, result, dest, count_per_spacing)
        if folder.name == "development":
            require(all(result["metrics"][a]["blank_fp"] == plan[a]["development_fp"] for a in ARMS),
                    "Adjacent operating point does not reproduce its registered development FP count")
        result.update(status="sensitivity_only", point=name)
        previous.write(dest / "summary.json", result)
        points[name] = dict(thresholds=thresholds, metrics=result["metrics"], details=f"{name}/summary.json")
    previous.write(folder / "nearby_points.json", dict(status="sensitivity_only", points=points))


def tie_report(previous, ev, root, dev, conf, co, preds, thresholds, points, common, weights):
    """Preserve actual neighboring counts, including ties, following seed 42's prespecified rule."""
    bracket = {a: points[a][1] for a in ARMS}
    rows = []
    for iid in co["blanks"]:
        row = {"image_id": iid}
        for arm in ARMS:
            scores = ev.sorted_valid(preds[arm], iid)[1]
            row[arm + "_exact_fp"] = (int((scores >= thresholds[arm]).sum())
                                      if thresholds[arm] is not None else None)
            for key, point in bracket[arm].items():
                row[f"{arm}_{key}_fp"] = int((scores >= point[1]).sum()) if point else None
        rows.append(row)
    previous.write_csv(dev / "blank_fp.csv", rows)
    plans = {}
    for side in ("below", "above"):
        plan = {}
        for arm in ARMS:
            threshold = thresholds[arm]
            if threshold is not None:
                name, (count, value) = "exact", (20, threshold)
            else:
                # If no upper point exists (fewer than 20 candidates total), keep its only available point.
                name = side if bracket[arm][side] is not None else "below"
                count, value = bracket[arm][name]
            plan[arm] = dict(point=name, development_fp=count, threshold=value)
        if plan not in plans.values():
            plans[f"nearby_{side}"] = plan
    sensitivity(previous, ev, dev, co, preds, plans, 20)
    previous.write(dev / "summary.json", dict(status="working_point_unattainable", thresholds=thresholds,
                   adjacent_points=bracket, n_blanks=len(rows), sensitivity="nearby_points.json", **common))
    frozen = dict(seed=common["seed"], weight_sha256=common["weight_sha256"], cohort_sha256=previous.CLOCK,
                  development_sha256=sha(dev / "summary.json"), thresholds=thresholds, sensitivity_plans=plans)
    previous.write(conf / "frozen.json", frozen)
    cohort, predictions = confirmation_predictions(previous, root, conf, weights, common)
    sensitivity(previous, ev, conf, cohort, predictions, plans, 40)
    previous.write(conf / "summary.json", dict(status="threshold_unavailable", sensitivity="nearby_points.json",
                   prediction_sha256={a: read(conf / f"{a}_identity.json")["prediction_sha256"] for a in ARMS},
                   **frozen))



def run(root, out, seed, archive=None, n60_dir=None):
    previous, ev = engine(root)
    reference = read(KIT / "evaluation/registered_results.json")
    out.mkdir(parents=True, exist_ok=True)
    if seed == 42:
        server_archive = root / "Pore_RT_N60_B384_S42_Results/N60_B384_S42_return.tar.gz"
        return seed42(previous, out, archive or (server_archive if server_archive.is_file() else None), reference)

    dev, conf = (out / stage for stage in STAGES)
    dev.mkdir(exist_ok=True)
    conf.mkdir(exist_ok=True)
    ref = reference["n15"][str(seed)]
    model_dirs = dict(N15=root / "Pore_RT_N15_Resolution_Results/384" / f"S{seed}",
                      N60=n60_dir or out / "n60")
    weights, files, weights_sha, pred_sha = registrations(seed, model_dirs, ref)
    co = previous.cohort(root)
    preds = {a: previous.load_pred(f, co) for a, f in files.items()}
    points = {a: previous.choose_threshold(ev, preds[a], co["blanks"]) for a in ARMS}
    thresholds = {a: points[a][0] for a in ARMS}
    common = dict(seed=seed, weight_sha256=weights_sha, development_prediction_sha256=pred_sha,
                  development_lock_sha256=previous.DLOCK, evaluator_sha256=S42_ENGINE)
    require(thresholds["N15"] == ref["threshold"], "N15 development operating point differs from replay")
    if any(v is None for v in thresholds.values()):
        return tie_report(previous, ev, root, dev, conf, co, preds, thresholds, points, common, weights)
    decision = previous.compare(ev, co, preds, thresholds, dev)
    split_pairs(previous, decision, dev, 20)
    require(decision["metrics"]["N15"] == ref["metrics"] and
            all(decision["metrics"][a]["blank_fp"] == 20 for a in ARMS),
            "Registered N15 replay or blank-image FP total mismatch")
    decision.update(status="development_complete", confirm=True, **common)
    previous.write(dev / "summary.json", decision)
    # Each model keeps its own fixed threshold, also when development gains are zero or negative.
    frozen = dict(seed=seed, weight_sha256=weights_sha, thresholds=thresholds, cohort_sha256=previous.CLOCK,
                  development_sha256=sha(dev / "summary.json"))
    previous.write(conf / "frozen.json", frozen)
    confirmation, predictions = confirmation_predictions(previous, root, conf, weights, common)
    result = previous.compare(ev, confirmation, predictions, thresholds, conf)
    split_pairs(previous, result, conf, 40)
    result.update(status="confirmation_complete", prediction_sha256={
        a: read(conf / f"{a}_identity.json")["prediction_sha256"] for a in ARMS}, **frozen)
    previous.write(conf / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(42, 142, 242))
    parser.add_argument("--archive", type=Path, help="Override the published seed 42 archive location")
    parser.add_argument("--n60-dir", type=Path, help="Completed compatible N60 run directory")
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve(), args.seed, args.archive, args.n60_dir)
