"""Preflight first. Training is available only through an explicit separate command."""
import os
for thread_variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[thread_variable] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

import benchmark as benchmark
import round2_runtime as runtime
from hard_negative_sampling_e2 import frozen_score, mixed_indices

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 142, 242]
CODE_FILES = ["e2_pilot.py", "hard_negative_sampling_e2.py", "prepare_e2_inputs.py",
              "E2_SPEC_ZH.md", "test_e2_pilot.py", "benchmark.py", "dataset.py", "projection.py",
              "round2_runtime.py", "prepare_main_simulation.py"]


def dump(path, value):
    runtime.json_write(path, value)


def environment():
    import PIL
    return dict(python=platform.python_version(), platform=platform.platform(),
                executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, pandas=pd.__version__, pillow=PIL.__version__,
                threads={k: os.environ[k] for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
                numerical_libraries=threadpool_info())


def write_rows(path, rows):
    if not rows:
        raise ValueError("Cannot write empty required table")
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def input_hashes(data):
    audit = json.loads((data / "N15/e2_input_audit.json").read_text())
    expected = audit["expected_sha256"]
    for name, digest in expected.items():
        if runtime.sha(data / "N15" / name) != digest:
            raise ValueError("Input changed: " + name)
    extra = ["round2_training_v1/models_27.json", "round2_prepared_v1/candidate_budget_preflight.csv",
             "round2_spec_v1/view_slots.csv", "round2_spec_v1/training_subsets.csv"]
    extra += [f"round2_training_v1/R2_N15_{arm}_S{seed}/model.json"
              for arm in "ABC" for seed in SEEDS]
    return {**{str((data / "N15" / n).relative_to(ROOT)): h for n, h in expected.items()},
            **{n: runtime.sha(ROOT / n) for n in extra}}


def build_views(data, seed, arm):
    slots = runtime.checked_slots(15, seed)
    arrays = list(runtime.view_arrays(15, seed, arm, data))
    metadata = []
    for stream, selector, column in [("base", "base_all_arms", "source_id"), ("extra", "extra", "source_id")]:
        for slot in slots[slots.stream.eq(selector)].sort_values("slot").itertuples():
            image_id = getattr(slot, column)
            if stream == "extra":
                image_id += "_paste" if arm == "B" else "_physics"
            metadata.append((stream, image_id))
    if len(arrays) != 1440 or len(metadata) != 1440:
        raise ValueError("View budget mismatch")
    identities = []
    lookup = {}
    codes = []
    for (features, labels), (stream, image_id) in zip(arrays, metadata):
        for candidate_row in range(len(labels)):
            identity = (stream, image_id, candidate_row)
            if identity not in lookup:
                lookup[identity] = len(identities)
                identities.append(identity)
            codes.append(lookup[identity])
    return np.vstack([x for x, y in arrays]), np.concatenate([y for x, y in arrays]), np.asarray(codes), identities


def export_draws(path, kind, selected, result, y, codes, identities):
    rows = []
    source_scenes = {r["image_id"]: r for r in map(json.loads,
        (runtime.SOURCE / "source_scenes.jsonl").read_text().splitlines())}
    pair_scenes = {r["pair_id"]: r for r in map(json.loads,
        (runtime.SOURCE / "pair_scenes.jsonl").read_text().splitlines())}
    for position, slot_index in enumerate(selected):
        code = int(codes[slot_index])
        stream, image_id, candidate_row = identities[code]
        unshuffled = int(result["permutation"][position])
        route = "positive" if y[slot_index] == 1 else "baseline_random"
        if kind == "improved" and y[slot_index] == 0:
            route = "hard" if unshuffled < 1250 else "random"
        scene = source_scenes[image_id] if stream == "base" else pair_scenes[image_id.rsplit("_", 1)[0]]
        radius = scene["recipe"]["radius_px"] if stream == "base" else (
            scene["pores"][0]["a"] if scene["pores"] else None)
        source_kind = scene["recipe"]["name"] if stream == "base" else scene["kind"]
        rows.append(dict(group_id=scene["group_id"], radius_px=radius, source_kind=source_kind,
                         final_position=position, expanded_slot_index=int(slot_index), stream=stream,
                         image_id=image_id, candidate_row=candidate_row, label=int(y[slot_index]),
                         draw_path=route, selector_score=result["negative_scores"].get(code),
                         in_hard_pool=code in result["hard_pool_codes"]))
    write_rows(path, rows)
    frame = pd.DataFrame(rows)
    frame["identity"] = list(zip(frame.stream, frame.image_id, frame.candidate_row))
    grouped = frame.groupby(["stream", "group_id", "source_kind", "radius_px", "draw_path"],
                            dropna=False).agg(draws=("label", "size"),
                                             unique_identities=("identity", "nunique"),
                                             score_mean=("selector_score", "mean"),
                                             score_min=("selector_score", "min"),
                                             score_max=("selector_score", "max"))
    grouped["repeated_draws"] = grouped.draws - grouped.unique_identities
    grouped.to_csv(path.with_name(path.stem + "_summary.csv"), encoding="utf-8-sig")


def preflight(data, out):
    if out.exists():
        raise ValueError("Fresh preflight directory required")
    out.mkdir(parents=True)
    before = input_hashes(data)
    models = json.loads((ROOT / "round2_training_v1/models_27.json").read_text())
    selectors = [models[f"R2_N15_A_S{s}"]["parameters"] for s in SEEDS]
    # Compare both copies of frozen A parameter exports.
    for seed, selector in zip(SEEDS, selectors):
        if selector != json.loads((ROOT / f"round2_training_v1/R2_N15_A_S{seed}/model.json").read_text()):
            raise ValueError("Selector exports disagree")
    records, truth, augmented, aug_truth = runtime.prepared_inputs(data / "N15")
    validation = list(records[records.split.eq("val")].itertuples())
    validation_cache = {}
    for row in validation:
        boxes, features = benchmark.proposal_set(row, truth[row.image_id])
        validation_cache[row.image_id + "__boxes"] = boxes
        validation_cache[row.image_id + "__features"] = features
    np.savez_compressed(out / "validation_features.npz", **validation_cache)
    audit_rows = []
    budgets = pd.read_csv(ROOT / "round2_prepared_v1/candidate_budget_preflight.csv")
    for arm in "BC":
        for seed in SEEDS:
            start = time.perf_counter()
            x, y, codes, identities = build_views(data, seed, arm)
            result = mixed_indices(y, codes, identities, x, selectors, seed)
            historical = models[f"R2_N15_{arm}_S{seed}"]["parameters"]
            baseline = result["baseline"]
            mean = x[baseline].mean(axis=0)
            scale = x[baseline].std(axis=0)
            if not np.allclose(mean, historical["scaler_mean"], rtol=1e-10, atol=1e-12):
                raise ValueError("Historical baseline sampling mean mismatch")
            if not np.allclose(scale, historical["scaler_scale"], rtol=1e-10, atol=1e-12):
                raise ValueError("Historical baseline sampling scale mismatch")
            budget = budgets[budgets.n_backgrounds.eq(15) & budgets.seed.eq(seed) & budgets.arm.eq(arm)].iloc[0]
            if np.sum(y == 0) != budget.available_negative or np.sum(y == 1) != budget.available_positive:
                raise ValueError("Historical candidate budget mismatch")
            old_pos = baseline[y[baseline] == 1]
            new_pos = result["improved"][y[result["improved"]] == 1]
            if not np.array_equal(old_pos, new_pos):
                raise ValueError("Positive sample order changed")
            for kind in ["baseline", "improved"]:
                selected = result[kind]
                if np.sum(y[selected] == 0) != 2500 or np.sum(y[selected] == 1) != 2500:
                    raise ValueError("Fit budget changed")
                prefix = f"{arm}_S{seed}_{kind}"
                np.savez_compressed(out / (prefix + ".npz"), X=x[selected], y=y[selected],
                                    expanded_slots=selected, original_positive=result["positive"],
                                    permutation=result["permutation"])
                export_draws(out / (prefix + "_draws.csv"), kind, selected, result, y, codes, identities)
            # Frozen-selector reconstruction checked against sklearn's forward implementation, with no fit.
            probe = x[result["hard"]]
            for selector in selectors:
                scaler = StandardScaler()
                scaler.mean_ = np.asarray(selector["scaler_mean"])
                scaler.scale_ = np.asarray(selector["scaler_scale"])
                scaler.n_features_in_ = 7
                logistic = LogisticRegression()
                logistic.classes_ = np.array([0, 1])
                logistic.coef_ = np.array([selector["class1_coef"]])
                logistic.intercept_ = np.array([selector["class1_intercept"]])
                logistic.n_features_in_ = 7
                reference = logistic.predict_proba(scaler.transform(probe))[:, 1]
                if not np.allclose(reference, frozen_score(probe, selector), atol=1e-14, rtol=0):
                    raise ValueError("Frozen selector forward reconstruction differs")
            selected_codes = codes[np.concatenate([result["hard"], result["random"]])]
            audit_rows.append(dict(arm=arm, seed=seed, available_negative=int(np.sum(y == 0)),
                                   available_positive=int(np.sum(y == 1)),
                                   unique_negative_identities=result["unique_negatives"],
                                   hard_pool_size=result["hard_pool_size"], hard_draws=1250,
                                   random_draws=1250, unique_selected_negative_identities=len(set(selected_codes)),
                                   random_draws_from_hard_pool=sum(int(codes[i]) in result["hard_pool_codes"]
                                                                   for i in result["random"]),
                                   positive_order_preserved=True, historical_sampling_replayed=True,
                                   elapsed_seconds=time.perf_counter() - start))
            print(f"Sampling passed: {arm} seed {seed}", flush=True)
    write_rows(out / "sampling_preflight.csv", audit_rows)
    if before != input_hashes(data):
        raise ValueError("Inputs changed during preflight")
    env = environment()
    dump(out / "environment.json", env)
    # Every input, source and prepared training array is pinned for the later training command.
    files = {str(p.relative_to(ROOT)): runtime.sha(p) for p in out.iterdir() if p.is_file()}
    files.update(before)
    files.update({name: runtime.sha(ROOT / name) for name in CODE_FILES})
    dump(out / "freeze.json", dict(status="E2_G1_PASSED_AWAITING_TRAINING_AUTHORIZATION",
                                  planned_models=12, sampling_pairs=6, fit_calls=0,
                                  models_trained=0, new_thresholds=0, confirmation_reads=0,
                                  selector="three historical frozen N15-A parameter exports",
                                  historical_fit_environment="unresolved; E2 uses newly fitted paired baselines",
                                  files_sha256=files, environment=env))
    print("E2 preflight passed. No training performed.", flush=True)


def evaluate(predictions, rows, truth, thresholds, folder):
    summary, per_image, per_instance, per_group = [], [], [], []
    for budget, (threshold, selection) in thresholds.items():
        for iou in [0.15, 0.30, 0.50]:
            counts = dict.fromkeys(benchmark.COUNTS, 0)
            pairs = both = blank_fp = blanks = 0
            for row in rows:
                boxes, scores = predictions[row.image_id]
                groups, instances = [], []
                c = benchmark.count_image(boxes[scores >= threshold], truth[row.image_id], iou,
                                          group_detail=groups, instance_detail=instances)
                for key in counts:
                    counts[key] += c[key]
                pair_groups = [g for g in groups if g["n_ref"] == 2]
                pairs += len(pair_groups)
                both += sum(g["n_matched"] == 2 for g in pair_groups)
                if c["gt"] == 0:
                    blanks += 1
                    blank_fp += c["fp"]
                context = dict(budget=budget, iou=iou, image_id=row.image_id, group_id=row.workpiece_id)
                per_image.append(dict(**context, **c))
                per_instance.extend(dict(**context, **detail) for detail in instances)
                per_group.extend(dict(**context, **detail) for detail in groups)
            if iou == 0.15 and counts["fp"] / counts["films"] > budget + 1e-12:
                raise ValueError("Selected validation threshold exceeds budget")
            summary.append(dict(budget=budget, iou=iou, **counts, **benchmark.rates(counts),
                                pairs=pairs, both=both, double_hit_rate=both / pairs if pairs else None,
                                blank_fp=blank_fp, blanks=blanks,
                                blank_fp_per_film=blank_fp / blanks if blanks else None))
    for name, table in [("metrics", summary), ("per_image", per_image),
                        ("per_instance", per_instance), ("per_group", per_group)]:
        write_rows(folder / (name + ".csv"), table)
    dump(folder / "thresholds.json", [
        dict(budget=b, threshold=float(t) if np.isfinite(t) else None, selection=s)
        for b, (t, s) in thresholds.items()])
    return summary


def retention(out):
    results = []
    for arm in "BC":
        differences = []
        for seed in SEEDS:
            tables = [pd.read_csv(out / f"{arm}_S{seed}_{kind}/metrics.csv")
                      for kind in ["baseline", "improved"]]
            old, new = [t[t.budget.eq(1) & t.iou.eq(0.15)].iloc[0] for t in tables]
            for row in [old, new]:
                for key, expected in [("films", 240), ("gt", 420), ("weak_gt", 104),
                                      ("pairs", 80), ("groups", 120)]:
                    if row[key] != expected:
                        raise ValueError("Missing or changed evaluation denominator: " + key)
                if not np.isfinite(row[["fp_per_film", "weak_recall", "double_hit_rate",
                                       "recall", "group_count_mae"]].to_numpy(float)).all():
                    raise ValueError("Missing evaluation metric")
            differences.append(dict(arm=arm, seed=seed, **{
                key: float(new[key] - old[key]) for key in
                ["fp_per_film", "weak_recall", "double_hit_rate", "recall", "group_count_mae"]}))
        write_rows(out / (arm + "_paired_differences.csv"), differences)
        frame = pd.DataFrame(differences)
        delta = frame.mean(numeric_only=True)
        checks = dict(fp_reduction=bool(delta.fp_per_film <= -0.05 + 1e-12),
                      two_seeds_reduce_fp=bool((frame.fp_per_film < 0).sum() >= 2),
                      weak_preserved=bool(delta.weak_recall >= -1e-12),
                      double_preserved=bool(delta.double_hit_rate >= -1e-12),
                      recall_tolerated=bool(delta.recall >= -0.005 - 1e-12),
                      count_mae_preserved=bool(delta.group_count_mae <= 1e-12))
        results.append(dict(arm=arm, checks=checks, passed=all(checks.values())))
    # Full C-B contrasts at every budget and IoU, paired by seed.
    contrast_rows = []
    for seed in SEEDS:
        tables = {(arm, kind): pd.read_csv(out / f"{arm}_S{seed}_{kind}/metrics.csv")
                  for arm in "BC" for kind in ["baseline", "improved"]}
        for budget in [1, .5, .25]:
            for iou in [.15, .30, .50]:
                for key in ["fp_per_film", "weak_recall", "double_hit_rate", "recall", "group_count_mae"]:
                    values = {}
                    for kind in ["baseline", "improved"]:
                        a, b = [tables[(arm, kind)] for arm in "BC"]
                        values[kind] = float(b[b.budget.eq(budget) & b.iou.eq(iou)].iloc[0][key] -
                                             a[a.budget.eq(budget) & a.iou.eq(iou)].iloc[0][key])
                    contrast_rows.append(dict(seed=seed, budget=budget, iou=iou, metric=key,
                                              baseline_C_minus_B=values["baseline"],
                                              improved_C_minus_B=values["improved"],
                                              change=values["improved"] - values["baseline"]))
    write_rows(out / "C_minus_B_contrasts.csv", contrast_rows)
    dump(out / "retention.json", dict(arms=results, passed=all(r["passed"] for r in results),
                                    role="development point-estimate gate; no confirmatory inference"))
    return results


def train(data, preflight_dir, out, authorize):
    if not authorize:
        raise ValueError("Training requires explicit --authorize-training after user review")
    if out.exists():
        raise ValueError("Fresh training directory required")
    freeze = json.loads((preflight_dir / "freeze.json").read_text())
    if freeze["status"] != "E2_G1_PASSED_AWAITING_TRAINING_AUTHORIZATION":
        raise ValueError("Preflight has not passed")
    for name, digest in freeze["files_sha256"].items():
        if runtime.sha(ROOT / name) != digest:
            raise ValueError("Frozen source or input changed: " + name)
    if environment() != freeze["environment"]:
        raise ValueError("Environment changed after preflight; rerun preflight in a fresh directory")
    input_hashes(data)
    out.mkdir(parents=True)
    dump(out / "execution_start.json", dict(models_planned=12, preflight_sha256=runtime.sha(preflight_dir / "freeze.json")))
    records, truth, _, _ = runtime.prepared_inputs(data / "N15")
    rows = list(records[records.split.eq("val")].itertuples())
    with np.load(preflight_dir / "validation_features.npz", allow_pickle=False) as cache:
        for arm in "BC":
            for seed in SEEDS:
                for kind in ["baseline", "improved"]:
                    name = f"{arm}_S{seed}_{kind}"
                    folder = out / name
                    folder.mkdir()
                    start = time.perf_counter()
                    try:
                        with np.load(preflight_dir / (name + ".npz"), allow_pickle=False) as fit_data:
                            x, y = fit_data["X"], fit_data["y"]
                        model = make_pipeline(StandardScaler(), LogisticRegression(
                            max_iter=800, solver="lbfgs", random_state=seed))
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            model.fit(x, y)
                        scaler, logistic = model.steps[0][1], model.steps[1][1]
                        if any(issubclass(w.category, ConvergenceWarning) for w in caught) or max(logistic.n_iter_) >= 800:
                            raise ValueError("Convergence review required")
                        parameters = dict(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                                          class1_coef=logistic.coef_[0].tolist(),
                                          class1_intercept=float(logistic.intercept_[0]))
                        dump(folder / "model.json", parameters)
                        predictions = {}
                        prediction_arrays = {}
                        max_error = 0.0
                        for row in rows:
                            features = cache[row.image_id + "__features"]
                            boxes = cache[row.image_id + "__boxes"]
                            score = model.predict_proba(features)[:, 1] if len(boxes) else np.array([])
                            reconstructed = frozen_score(features, parameters)
                            max_error = max(max_error, float(np.max(np.abs(score - reconstructed), initial=0)))
                            predictions[row.image_id] = boxes, score
                            prediction_arrays[row.image_id + "__boxes"] = boxes
                            prediction_arrays[row.image_id + "__scores"] = score
                        if max_error > 1e-12:
                            raise ValueError("Exported model score mismatch")
                        thresholds = benchmark.choose_thresholds(predictions, rows, truth, [1., .5, .25], .15)
                        evaluate(predictions, rows, truth, thresholds, folder)
                        np.savez_compressed(folder / "validation_predictions.npz", **prediction_arrays)
                        dump(folder / "completion.json", dict(status="COMPLETE", fit_calls=1,
                            fit_rows=len(y), positive_rows=int(np.sum(y == 1)), negative_rows=int(np.sum(y == 0)),
                            n_iter=logistic.n_iter_.tolist(), warnings=[str(w.message) for w in caught],
                            export_max_error=max_error, elapsed_seconds=time.perf_counter()-start))
                        print("Completed", name, flush=True)
                    except Exception as error:
                        dump(folder / "failure.json", dict(status="FAILED_REVIEW_REQUIRED", error=str(error)))
                        raise
    results = retention(out)
    final_inputs = input_hashes(data)
    if any(freeze["files_sha256"].get(k) != v for k, v in final_inputs.items()):
        raise ValueError("Inputs changed")
    files = {str(p.relative_to(out)): runtime.sha(p) for p in out.rglob("*") if p.is_file()}
    dump(out / "completion.json", dict(status="ALL_12_DEVELOPMENT_MODELS_COMPLETE",
        model_count=12, retention_passed=all(r["passed"] for r in results), files_sha256=files,
        confirmation_evaluated=False, environment=environment()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "train"])
    parser.add_argument("--data", type=Path, default=ROOT / "inputs")
    parser.add_argument("--preflight", type=Path, default=ROOT / "preflight_e2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if args.command == "preflight":
        def forbid(*args, **kwargs):
            raise RuntimeError("Fit and threshold selection forbidden during preflight")
        with patch.object(StandardScaler, "fit", forbid), patch.object(LogisticRegression, "fit", forbid), \
             patch.object(benchmark, "choose_thresholds", forbid):
            preflight(data, out)
    else:
        train(data, args.preflight.resolve(), out, args.authorize_training)


if __name__ == "__main__":
    main()
