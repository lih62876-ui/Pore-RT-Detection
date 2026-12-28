"""Model changes and common N15 development scoring at IoU 0.50."""

import inspect
import textwrap

import numpy as np
import torch

IOU = 0.50


def model_overrides(stride8):
    if not stride8:
        return {"HGNetv2": {"pretrained": False}}
    return {
        "HGNetv2": {"pretrained": False, "return_idx": [1, 2, 3]},
        "HybridEncoder": {
            "in_channels": [256, 512, 1024],
            "feat_strides": [8, 16, 32],
            "use_encoder_idx": [2],
        },
        "DFINETransformer": {
            "feat_channels": [128, 128, 128],
            "feat_strides": [8, 16, 32],
            "num_levels": 3,
            "num_points": [6, 6, 6],
        },
    }


def enable_sqrt_quality(criterion):
    method = criterion.loss_labels_vfl
    source = textwrap.dedent(inspect.getsource(method))
    old = "target_score_o[idx] = ious.to(target_score_o.dtype)"
    if source.count(old) != 1:
        raise ValueError("Unexpected VFL implementation")
    # VFL uses this value for both the BCE target and the positive loss weight.
    source = source.replace(old, "target_score_o[idx] = ious.clamp(0, 1).sqrt().to(target_score_o.dtype)")
    scope = dict(method.__func__.__globals__)
    exec(compile(source, "<sqrt-vfl>", "exec"), scope)
    criterion.loss_labels_vfl = scope[method.__name__].__get__(criterion)


def load_stride8_weights(model, weights):
    original = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    kept = {}
    fresh = []
    for name, value in model.state_dict().items():
        source = name
        for prefix in ("encoder.input_proj.", "encoder.downsample_convs.", "encoder.pan_blocks."):
            if name.startswith(prefix):
                index, tail = name[len(prefix):].split(".", 1)
                source = f"{prefix}{int(index) - 1}.{tail}"
                break
        if ("score_head." in name or name == "decoder.denoising_class_embed.weight"
                or name in {"decoder.anchors", "decoder.valid_mask"}
                or ".num_points_scale" in name):
            fresh.append(name)
        elif source in original and original[source].shape == value.shape:
            kept[name] = original[source]
        else:
            fresh.append(name)
    # PyTorch's BatchNorm loader tolerates absent legacy counters. Supply the
    # explicitly initialized counters so all other missing keys remain auditable.
    fresh_counters = {name: model.state_dict()[name] for name in fresh
                      if name.endswith(".num_batches_tracked")}
    result = model.load_state_dict({**kept, **fresh_counters}, strict=False)
    if set(result.missing_keys) != set(fresh) - fresh_counters.keys() or result.unexpected_keys:
        raise ValueError(f"Unexpected stride-8 weight mapping: {result}")
    return len(kept), fresh


def overlaps(boxes, gt):
    inter = np.maximum(0, np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
                       - np.maximum(boxes[:, None, :2], gt[None, :, :2])).prod(axis=2)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)[:, None] + (
        gt[:, 2:] - gt[:, :2]).prod(axis=1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def ap50(predictions, rows, truth, box_columns):
    candidates = []
    targets = 0
    for row in rows:
        key = row.image_id
        boxes, scores = predictions[key]
        gt = truth[key][box_columns].to_numpy(dtype=float)
        targets += len(gt)
        matrix = overlaps(boxes, gt)
        used = np.zeros(len(gt), dtype=bool)
        for i in np.argsort(-scores, kind="stable"):
            eligible = np.flatnonzero((matrix[i] >= IOU) & ~used)
            if len(eligible):
                used[eligible[np.argmax(matrix[i, eligible])]] = True
            candidates.append((float(scores[i]), bool(len(eligible))))
    if not targets:
        raise ValueError("AP50 requires annotated pores")
    if not candidates:
        return 0.0
    candidates.sort(key=lambda item: -item[0])
    tp = np.cumsum([hit for _, hit in candidates])
    recall = tp / targets
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.where(indices < len(tp), envelope[np.minimum(indices, len(tp)-1)], 0).mean())


def score_predictions(predictions, rows, truth, thresholds, benchmark):
    total = dict.fromkeys(benchmark.COUNTS, 0)
    budget, (threshold, selection) = next(iter(thresholds.items()))
    images, instances, groups = [], [], []
    weak_covered = near_covered = near_total = near_hit = all_pairs = 0
    for row in rows:
        key = row.image_id
        boxes, scores = predictions[key]
        refs = truth[key]
        group_detail, instance_detail = [], []
        counts = benchmark.count_image(boxes[scores >= threshold], refs, IOU,
                                       group_detail=group_detail, instance_detail=instance_detail)
        context = dict(image_id=key, group_id=row.workpiece_id)
        images.append(dict(**context, **counts))
        eligible = overlaps(boxes, refs[benchmark.BOX].to_numpy(dtype=float)) >= IOU
        above = scores >= threshold
        for j, detail in enumerate(instance_detail):
            if detail["weak"] and eligible[:, j].any():
                weak_covered += 1
            state = ("hit" if detail["hit"] else
                     "matching_conflict" if (eligible[:, j] & above).any() else
                     "below_threshold" if eligible[:, j].any() else "no_eligible_candidate")
            instances.append(dict(**context, **detail, state=state,
                                  eligible_candidates=int(eligible[:, j].sum())))
        for detail in group_detail:
            is_pair = detail["n_ref"] == 2
            all_pairs += is_pair
            near = is_pair and key.endswith(("pair055", "pair085"))
            groups.append(dict(**context, **detail, near_pair=near))
            if near:
                near_total += 1
                near_hit += detail["n_matched"] == 2
                group_refs = refs[refs.cluster_id == detail["cluster_id"]]
                near_covered += len(benchmark.match_boxes(
                    boxes, group_refs[benchmark.BOX].to_numpy(dtype=float), IOU)) == 2
        for k in total:
            total[k] += counts[k]
    if not (total["films"] and total["weak_gt"] and near_total):
        raise ValueError("Missing films, weak pores, or near pairs")
    if total["fp"] / total["films"] > budget + 1e-12:
        raise ValueError("Exceeded development calibration budget")
    tp, fp, gt = (total[k] for k in ("tp", "fp", "gt"))
    metrics = dict(iou=IOU, budget=budget, **total, **benchmark.rates(total),
                   ap50=ap50(predictions, rows, truth, benchmark.BOX),
                   weak_candidate_coverage=weak_covered / total["weak_gt"],
                   pairs=all_pairs, near_pair_count=near_total, near_pair_hits=near_hit,
                   near_pair_double_hit_rate=near_hit / near_total,
                   near_pair_candidate_coverage=near_covered / near_total,
                   precision=tp / (tp + fp) if tp + fp else None,
                   f1=2 * tp / (gt + tp + fp))
    return metrics, images, instances, groups
