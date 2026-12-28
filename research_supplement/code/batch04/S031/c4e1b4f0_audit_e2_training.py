"""Read-only model-score and independent tabular reconciliation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import round2_runtime as runtime

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "training_e2_01"

def audit():
    completion = json.loads((OUT / "completion.json").read_text())
    if completion["model_count"] != 12:
        raise ValueError("Incomplete grid")
    for name, h in completion["files_sha256"].items():
        if runtime.sha(OUT / name) != h:
            raise ValueError("Training artifact changed: " + name)
    frozen = json.loads((ROOT / "preflight_e2/freeze.json").read_text())
    for name, h in frozen["files_sha256"].items():
        if runtime.sha(ROOT / name) != h:
            raise ValueError("Preflight source/input changed")
    audit_rows = []
    all_metrics = []
    per_seed = []
    historical = json.loads((ROOT / "round2_training_v1/models_27.json").read_text())
    with np.load(ROOT / "preflight_e2/validation_features.npz", allow_pickle=False) as features:
        for arm in "BC":
            for seed in [42, 142, 242]:
                for kind in ["baseline", "improved"]:
                    run = f"{arm}_S{seed}_{kind}"
                    folder = OUT / run
                    fit = json.loads((folder / "completion.json").read_text())
                    if fit["fit_calls"] != 1 or fit["positive_rows"] != 2500 or fit["negative_rows"] != 2500:
                        raise ValueError("Actual fit budget differs")
                    params = json.loads((folder / "model.json").read_text())
                    threshold_rows = json.loads((folder / "thresholds.json").read_text())
                    thresholds = {r["budget"]: r for r in threshold_rows}
                    error = 0.
                    with np.load(folder / "validation_predictions.npz", allow_pickle=False) as pred:
                        for name in features.files:
                            if not name.endswith("__features"):
                                continue
                            iid = name.removesuffix("__features")
                            x = features[name]
                            score = expit(((x - np.asarray(params["scaler_mean"])) /
                                           np.asarray(params["scaler_scale"])) @
                                           np.asarray(params["class1_coef"]) + params["class1_intercept"])
                            error = max(error, float(np.max(np.abs(score-pred[iid+"__scores"]), initial=0)))
                            np.testing.assert_array_equal(features[iid+"__boxes"], pred[iid+"__boxes"])
                        if error > 1e-12:
                            raise ValueError("Score export mismatch")
                        metrics = pd.read_csv(folder / "metrics.csv")
                        image = pd.read_csv(folder / "per_image.csv")
                        instance = pd.read_csv(folder / "per_instance.csv")
                        group = pd.read_csv(folder / "per_group.csv")
                        if len(metrics) != 9 or len(image) != 2160 or len(instance) != 3780 or len(group) != 1080:
                            raise ValueError("Evaluation row budget differs")
                        for row in metrics.itertuples(index=False):
                            images = image[image.budget.eq(row.budget) & image.iou.eq(row.iou)]
                            instances = instance[instance.budget.eq(row.budget) & instance.iou.eq(row.iou)]
                            groups = group[group.budget.eq(row.budget) & group.iou.eq(row.iou)]
                            weak = instances.weak.eq(True)
                            pairs = groups[groups.n_ref.eq(2)]
                            if instances.hit.sum() != row.tp or (weak & instances.hit).sum() != row.weak_tp:
                                raise ValueError("Instance counts differ")
                            if pairs.n_matched.eq(2).sum() != row.both or len(pairs) != row.pairs:
                                raise ValueError("Independent pair count differs")
                            if (groups.n_local_calls - groups.n_ref).abs().sum() != row.count_abs:
                                raise ValueError("Local count absolute error differs")
                            if images.fp.sum() != row.fp or images.tp.sum() != row.tp:
                                raise ValueError("Per-image totals differ")
                            predicted = 0
                            threshold = thresholds[row.budget]["threshold"]
                            for iid in images.image_id:
                                threshold_value = np.inf if threshold is None else threshold
                                predicted += int(np.sum(pred[iid+"__scores"] >= threshold_value))
                            if predicted != row.tp + row.fp:
                                raise ValueError("Threshold candidate counts differ")
                            if row.iou == .15:
                                selection = thresholds[row.budget]["selection"]
                                if row.tp != selection["val_tp"] or row.fp != selection["val_fp"]:
                                    raise ValueError("Frozen threshold selection totals differ")
                            recalculated = dict(recall=row.tp/row.gt, weak_recall=row.weak_tp/row.weak_gt,
                                                double_hit_rate=row.both/row.pairs, fp_per_film=row.fp/row.films,
                                                group_count_mae=row.count_abs/row.groups)
                            for metric, value in recalculated.items():
                                if abs(value-getattr(row, metric)) > 1e-12:
                                    raise ValueError("Metric denominator differs")
                            all_metrics.append(dict(run_id=run, arm=arm, seed=seed, kind=kind, **row._asdict()))
                            if row.budget == 1 and row.iou == .15:
                                per_seed.append(dict(run_id=run, arm=arm, seed=seed, kind=kind, **recalculated))
                    old_difference = None
                    if kind == "baseline":
                        old = historical[f"R2_N15_{arm}_S{seed}"]["parameters"]
                        old_difference = max(float(np.max(np.abs(np.asarray(params[k])-np.asarray(old[k]))))
                                             for k in params)
                    audit_rows.append(dict(run_id=run, scores_max_error=error,
                        per_image_rows=2160, instance_rows=3780, group_rows=1080,
                        baseline_max_parameter_difference_from_historical=old_difference,
                        n_iter=fit["n_iter"], warnings=fit["warnings"]))
    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(OUT / "all_metrics_108.csv", index=False)
    seed_frame = pd.DataFrame(per_seed)
    seed_frame.to_csv(OUT / "primary_seed_metrics_12.csv", index=False)
    keys = ["recall", "weak_recall", "double_hit_rate", "fp_per_film", "group_count_mae"]
    means = seed_frame.groupby(["arm", "kind"])[keys].mean().reset_index()
    means.to_csv(OUT / "primary_mean_metrics_4.csv", index=False)
    gates = []
    for arm in "BC":
        part = seed_frame[seed_frame.arm.eq(arm)]
        old = part[part.kind.eq("baseline")].set_index("seed")
        new = part[part.kind.eq("improved")].set_index("seed")
        delta = new[keys] - old[keys]
        for metric, condition, passed in [
            ("fp_per_film", "mean reduction >= 0.05/image", delta.fp_per_film.mean() <= -.05+1e-12),
            ("fp_seed_direction", "at least 2/3 decrease", (delta.fp_per_film < 0).sum() >= 2),
            ("weak_recall", "mean change >= 0", delta.weak_recall.mean() >= -1e-12),
            ("double_hit_rate", "mean change >= 0", delta.double_hit_rate.mean() >= -1e-12),
            ("recall", "mean change >= -0.005", delta.recall.mean() >= -.005-1e-12),
            ("group_count_mae", "mean change <= 0", delta.group_count_mae.mean() <= 1e-12)]:
            gates.append(dict(arm=arm, metric=metric, condition=condition,
                              change=float((delta.fp_per_film < 0).sum()) if metric=="fp_seed_direction"
                              else float(delta[metric].mean()), passed=bool(passed)))
        recorded = pd.read_csv(OUT / (arm + "_paired_differences.csv")).set_index("seed")
        if not np.allclose(delta[keys], recorded.loc[delta.index, keys], atol=1e-12, rtol=0):
            raise ValueError("Paired changes differ")
    gates_frame = pd.DataFrame(gates)
    gates_frame.to_csv(OUT / "retention_checks_12.csv", index=False)
    gate = json.loads((OUT / "retention.json").read_text())
    for arm in gate["arms"]:
        expected = gates_frame[gates_frame.arm.eq(arm["arm"])].passed.all()
        if bool(expected) != arm["passed"]:
            raise ValueError("Retained decision differs")
    report = dict(status="TRAINING_SCORE_AND_TABULAR_AUDIT_PASSED", models=12,
                  fit_calls_recorded=12, validation_score_reconstructions=2880,
                  metric_rows_verified=108, per_image_rows_verified=25920,
                  instance_rows_verified=45360, group_rows_verified=12960,
                  retention_passed=False, runs=audit_rows,
                  note="Audit performs no refit and does not read confirmation data. Baseline parameter differences are descriptive.")
    runtime.json_write(OUT / "training_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    audit()
