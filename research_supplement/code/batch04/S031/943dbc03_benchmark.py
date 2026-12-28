"""Train the CPU pore-candidate baseline or score imported detectors on untouched films.

Inputs are the records.csv/instances.csv format produced by dataset.py. Coordinates
use XYXY with exclusive upper bounds. One independently scored region or full
image per validation/test film is supported. Crop mosaicking belongs upstream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, label, find_objects
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BOX = ["x_min", "y_min", "x_max", "y_max"]
METRICS = ["recall", "weak_recall", "fp_per_film", "group_count_mae",
           "group_deficit_per_group", "merge_group_rate", "dense_instance_recall"]
COUNTS = ["films", "gt", "tp", "fp", "weak_gt", "weak_tp", "groups",
          "count_abs", "count_deficit", "merge_groups", "dense_gt", "dense_tp", "weak_unknown_gt"]
MODEL_ARMS = ["real_conventional", "real_paste", "real_physics"]


def table(path, required):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    return frame


def flag(value):
    v = str(value).strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    raise ValueError(f"Expected 0/1 for a boolean, got {value!r}")


def load_data(folder, instances=None):
    folder = Path(folder)
    records = table(folder/"records.csv", ["image_id", "workpiece_id", "film_id", "domain",
                    "variant", "split", "image_path", "roi_path", "polarity", "white_level",
                    "normal_reviewed", "parent_image_id", "pair_id"])
    if records.empty or records.image_id.duplicated().any():
        raise ValueError("Image IDs must be nonempty and unique within the manifest")
    for col in ("image_id", "workpiece_id", "film_id", "image_path", "split", "domain"):
        if records[col].str.strip().eq("").any():
            raise ValueError(f"Missing {col}")
    if set(records.domain) - {"archive", "demo"}:
        raise ValueError("domain must be archive or demo")
    if (folder/"SYNTHETIC_DEMO.txt").exists() and records.domain.ne("demo").any():
        raise ValueError("Synthetic fixture directory cannot be declared archival")
    records["folder"] = str(folder.resolve())
    gt = table(instances if instances is not None else folder/"instances.csv", ["image_id", "instance_id", "cluster_id", "weak",
                                       "cx_px", "cy_px", *BOX])
    if not set(gt.image_id) <= set(records.image_id) or gt.duplicated(["image_id", "instance_id"]).any():
        raise ValueError("Unknown image in reference labels or duplicate per-image instance ID")
    if gt.instance_id.str.strip().eq("").any():
        raise ValueError("Empty instance identifier")
    for col in [*BOX, "cx_px", "cy_px"]:
        gt[col] = pd.to_numeric(gt[col], errors="raise")
    if not np.isfinite(gt[[*BOX, "cx_px", "cy_px"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite reference geometry")
    if len(gt) and ((gt.x_max <= gt.x_min) | (gt.y_max <= gt.y_min)
                      | (gt.cx_px < gt.x_min) | (gt.cx_px >= gt.x_max)
                      | (gt.cy_px < gt.y_min) | (gt.cy_px >= gt.y_max)).any():
        raise ValueError("Invalid reference box or centre outside box")
    gt["weak"] = pd.array([flag(v) if v.strip() else pd.NA for v in gt.weak], dtype="boolean")
    groups = {k: v.reset_index(drop=True) for k, v in gt.groupby("image_id", sort=False)}
    return records, {i: groups.get(i, gt.iloc[:0].copy()) for i in records.image_id}


def validate_original(rec):
    if set(rec.variant) != {"original"} or len(set(rec.domain)) != 1:
        raise ValueError("Original manifest must contain one domain and exclusively original images")
    if set(rec.split) != {"train", "val", "test"}:
        raise ValueError("Original manifest must include train, val and test")
    for col in ("workpiece_id", "film_id"):
        if rec.groupby(col).split.nunique().gt(1).any():
            raise ValueError(f"Across-split leakage in {col}")
    if rec[rec.split.isin(["val", "test"])].film_id.duplicated().any():
        raise ValueError("Evaluation needs one predeclared full scored region or one full image per film")


def check_pairs(rec, aug, aug_gt):
    """Parent ROI geometry is checked once by prepare_references before pairing."""
    if set(aug.variant) != {"physics", "paste"} or set(aug.split) != {"train"}:
        raise ValueError("Augmentation requires paired train-only physics and paste records")
    if set(rec.image_id) & set(aug.image_id) or set(rec.domain) != set(aug.domain):
        raise ValueError("Original and generated manifests must have disjoint IDs and matching domains")
    if aug.pair_id.str.strip().eq("").any():
        raise ValueError("Empty pair_id")
    counts = aug.groupby(["pair_id", "variant"]).size().unstack(fill_value=0)
    if not (counts == 1).all().all():
        raise ValueError("Need exactly one physics and one paste sample per pair_id")
    parents = rec.set_index("image_id")
    for _, pair in aug.groupby("pair_id", sort=False):
        a, b = list(pair.itertuples())
        parent_id = a.parent_image_id
        if parent_id != b.parent_image_id or parent_id not in parents.index:
            raise ValueError("Mismatched or unknown parent")
        parent = parents.loc[parent_id]
        if (parent.split != "train" or not flag(parent.normal_reviewed)
                or a.workpiece_id != parent.workpiece_id or b.workpiece_id != parent.workpiece_id
                or a.film_id != parent.film_id or b.film_id != parent.film_id):
            raise ValueError("Generated image must inherit a reviewed normal training parent")
        cols = ["instance_id", *BOX, "cluster_id", "cx_px", "cy_px"]
        def canonical(image_id):
            return aug_gt[image_id][cols].sort_values("instance_id").reset_index(drop=True)
        if not canonical(a.image_id).equals(canonical(b.image_id)):
            raise ValueError("Physics and paste must use the same reference geometry")


def pixels(row):
    folder = Path(row.folder)
    with Image.open(folder / row.image_path) as im:
        image = np.asarray(im).astype(np.float32)
    if image.ndim != 2:
        raise ValueError(f"{row.image_id}: expected grayscale image")
    if row.roi_path:
        with Image.open(folder / row.roi_path) as im:
            roi = np.asarray(im) > 0
    else:
        roi = np.ones(image.shape, bool)
    white, polarity = float(row.white_level), float(row.polarity)
    if (roi.shape != image.shape or not roi.any() or polarity not in (-1, 1)
            or not np.isfinite(image).all() or not np.isfinite(white) or white <= 0 or image.min() < 0 or image.max() > white):
        raise ValueError(f"{row.image_id}: check ROI, image range, white level and polarity")
    return image / white, roi, polarity, white


def centre_in_roi(x, y, roi):
    # Coordinates refer to pixel centres; half pixels resolve toward increasing index.
    iy = np.floor(np.asarray(y) + .5).astype(int)
    ix = np.floor(np.asarray(x) + .5).astype(int)
    inside = (iy >= 0) & (iy < roi.shape[0]) & (ix >= 0) & (ix < roi.shape[1])
    keep = np.zeros(iy.shape, bool)
    keep[inside] = roi[iy[inside], ix[inside]]
    return keep


def prepare_references(records, refs):
    """A reviewed training ROI may come from a film with pores elsewhere."""
    excluded = {}
    for row in records.itertuples(index=False):
        sub = refs[row.image_id]
        if sub.empty:
            continue
        _, roi, _, _ = pixels(row)
        box = sub[BOX].to_numpy(float)
        h,w = roi.shape
        if (box[:,:2]<0).any() or (box[:,2]>w).any() or (box[:,3]>h).any():
            raise ValueError(f"{row.image_id}: reference box outside image")
        if flag(row.normal_reviewed):
            for x0,y0,x1,y1 in box:
                tile=roi[int(np.floor(y0)):int(np.ceil(y1)),int(np.floor(x0)):int(np.ceil(x1))]
                if tile.any():
                    raise ValueError(f"{row.image_id}: reference pore intersects reviewed-normal background")
        keep = centre_in_roi(sub.cx_px,sub.cy_px,roi)
        if not keep.all():
            if row.split != "train":
                raise ValueError(f"{row.image_id}: validation/test reference centres must lie in scored ROI")
            refs[row.image_id] = sub.loc[keep].reset_index(drop=True)
            excluded[row.image_id] = int((~keep).sum())
    return excluded


def candidates(image, roi, polarity, white):
    """Single morphological peak per local maximum across four matched scales.

    Training adjusts candidate scores, not peak splitting or a segmentation mask.
    """
    img = image * polarity
    sigma = np.array([0.9, 1.5, 2.4, 3.8])
    fine = img - gaussian_filter(img, 1.)
    centered = fine[roi] - np.median(fine[roi])
    noise = max(1.4826 * np.median(np.abs(centered)), .5 / white)
    filtered = []
    for s in sigma:
        filtered.append((gaussian_filter(img, s) - gaussian_filter(img, s*2.2)) / noise)
    stack = np.asarray(filtered)
    peak = stack.max(axis=0)
    maxima = roi & (peak >= .28) & (peak == maximum_filter(peak, size=3, mode="nearest"))
    yy, xx = np.nonzero(maxima)
    if not len(xx):
        return np.empty((0, 4)), np.empty((0, 7))
    # Resolve flat adjacent pixels deterministically with one point per plateau.
    regions, _ = label(maxima, structure=np.ones((3,3), int))
    ys, xs = [], []
    for index, section in enumerate(find_objects(regions), start=1):
        local = regions[section] == index
        local_y, local_x = np.argwhere(local)[0]
        ys.append(section[0].start + local_y)
        xs.append(section[1].start + local_x)
    yy, xx = np.array(ys), np.array(xs)
    s = sigma[np.argmax(stack[:, yy, xx], axis=0)]
    half = 1.65 * s
    h, w = image.shape
    box = np.column_stack([np.maximum(0., xx-half), np.maximum(0., yy-half),
                           np.minimum(w, xx+half+1), np.minimum(h, yy+half+1)])
    features = np.column_stack([stack[:, yy, xx].T, s, fine[yy, xx]/noise, peak[yy, xx]])
    return box, features


def ious(pred, refs):
    p, g = np.asarray(pred, float).reshape(-1, 4), np.asarray(refs, float).reshape(-1, 4)
    intersect = (np.minimum(p[:, None, 2:], g[None, :, 2:]) -
                 np.maximum(p[:, None, :2], g[None, :, :2])).clip(min=0).prod(axis=2)
    area = np.prod(p[:, 2:]-p[:, :2], axis=1)[:, None] + np.prod(g[:, 2:]-g[:, :2], axis=1)[None,:]
    return intersect / np.maximum(1e-15, area-intersect)


def match_boxes(boxes, refs, cutoff):
    """Maximise count of eligible matches first, then their total IoU."""
    sim = ious(boxes, refs)
    if not sim.size:
        return {}
    keep = np.flatnonzero((sim >= cutoff).any(axis=1))
    if not len(keep):
        return {}
    active = sim[keep]
    weights = np.where(active >= cutoff, min(active.shape)+1.+active, 0.)
    pi, gi = linear_sum_assignment(-weights)
    return {int(keep[p]): int(g) for p,g in zip(pi,gi) if weights[p,g] > 0}


def count_image(boxes, refs, cutoff=.15, include_groups=True, *, group_detail=None, instance_detail=None):
    boxes = np.asarray(boxes, float).reshape(-1,4)
    labels = refs[BOX].to_numpy(dtype=float)
    matches = match_boxes(boxes, labels, cutoff)
    hit = np.zeros(len(labels), bool)
    hit[list(matches.values())] = True
    weak = refs.weak.fillna(False).to_numpy(dtype=bool)
    counts = dict.fromkeys(COUNTS, 0)
    counts.update(films=1, gt=len(refs), tp=len(matches), fp=len(boxes)-len(matches),
                  weak_gt=int(weak.sum()), weak_tp=int((weak & hit).sum()),
                  weak_unknown_gt=int(refs.weak.isna().sum()))
    if instance_detail is not None:
        inverse = {v:k for k,v in matches.items()}
        for j,reference in enumerate(refs.itertuples(index=False)):
            k = inverse.get(j)
            instance_detail.append({"instance_id":reference.instance_id, "cluster_id":reference.cluster_id,
                         "weak":(bool(reference.weak) if not pd.isna(reference.weak) else None),
                         "hit":k is not None,"matched_x_min":boxes[k,0] if k is not None else None,
                         "matched_y_min":boxes[k,1] if k is not None else None,
                         "matched_x_max":boxes[k,2] if k is not None else None,
                         "matched_y_max":boxes[k,3] if k is not None else None})
    if not include_groups or refs.empty:
        return counts
    centers = refs[["cx_px","cy_px"]].to_numpy(float)
    ids = refs.cluster_id.to_numpy(str)
    groups = {key:np.flatnonzero(ids==key) for key in sorted(set(ids)) if key}
    owners = {}
    # Matched detections belong to the matching reference. Attribute unmatched
    # detections in a group envelope to its nearest member, without double count.
    dp = (boxes[:, :2] + boxes[:, 2:] - 1.) / 2.
    for j, center in enumerate(dp):
        if j in matches:
            owners[j] = ids[matches[j]]
            continue
        options = []
        for key, members in groups.items():
            group_boxes = labels[members]
            lower, upper = group_boxes[:,:2].min(axis=0), group_boxes[:,2:].max(axis=0)
            if np.all(center >= lower) and np.all(center < upper):
                options.append((np.linalg.norm(centers[members]-center, axis=1).min(), key))
        if options:
            owners[j] = min(options)[1]
    for key, members in groups.items():
        if len(members) < 2:
            raise ValueError("A dense group must contain at least two independently labelled pores")
        assigned = [k for k, value in owners.items() if value == key]
        size, count = len(members), len(assigned)
        merged = False
        for j in assigned:
            if j not in matches:
                continue
            covers = ((centers[members] >= boxes[j,:2]) & (centers[members] < boxes[j,2:])).all(axis=1)
            if covers.sum() >= 2 and (covers & ~hit[members]).any() and covers[np.argmax(members == matches[j])]:
                merged = True
        if group_detail is not None:
            group_detail.append({"cluster_id":key,"n_ref":size,"n_local_calls":count,
                                 "n_matched":int(hit[members].sum()),"count_error_signed":count-size,
                                 "under_count":max(size-count,0),"merge_proxy":int(merged)})
        counts["groups"] += 1
        counts["count_abs"] += abs(count-size)
        counts["count_deficit"] += max(size-count, 0)
        counts["merge_groups"] += int(merged)
        counts["dense_gt"] += size
        counts["dense_tp"] += int(hit[members].sum())
    return counts


def rates(counts):
    names = [("tp","gt"),("weak_tp","weak_gt"),("fp","films"),("count_abs","groups"),
             ("count_deficit","groups"),("merge_groups","groups"),("dense_tp","dense_gt")]
    return {metric: float(counts[a]/counts[b]) if counts[b] else None
            for metric,(a,b) in zip(METRICS,names)}


def proposal_set(row, refs, *, augment_rng=None):
    image, roi, polarity, white = pixels(row)
    if len(refs) and not centre_in_roi(refs.cx_px, refs.cy_px, roi).all():
        raise ValueError(f"{row.image_id}: a labelled centre is outside the assessment ROI")
    if augment_rng is not None:
        # Preserve XY coordinates while varying acquisition-like image quality.
        image = gaussian_filter(image, augment_rng.uniform(.05,.65))
        amp = augment_rng.uniform(0.,.0035)
        image = np.clip(image + augment_rng.normal(0,amp,image.shape), 0.,1.)
    box, features = candidates(image, roi, polarity, white)
    return box, features


def labels_for(box, gt, cutoff):
    overlaps = ious(box, gt[BOX].to_numpy(float))
    max_iou = overlaps.max(axis=1) if overlaps.shape[1] else np.zeros(len(box))
    return np.where(max_iou >= cutoff, 1, np.where(max_iou < cutoff/3, 0, -1))


def train_detectors(rec, aug, gt, aug_gt, cutoff, n_per_class, seed):
    cache = {}
    for row in rec.itertuples(index=False):
        cache[row.image_id] = proposal_set(row, gt[row.image_id])
    base = [r for r in rec.itertuples(index=False) if r.split == "train"]
    regular = []
    for row in base:
        boxes, feats = cache[row.image_id]
        regular.append((feats, labels_for(boxes, gt[row.image_id], cutoff)))
    rng = np.random.default_rng(seed)
    methods = {}
    extras = {}
    for name, mode in zip(MODEL_ARMS, ["ordinary", "paste", "physics"]):
        additions = []
        paired = aug[aug.variant.eq("paste" if mode == "ordinary" else mode)].sort_values("pair_id")
        selected = rng.permutation(len(base)).tolist()
        for n, row in enumerate(paired.itertuples(index=False)):
            if mode == "ordinary":
                reference = base[selected[n % len(base)]]
                boxes, feats = proposal_set(reference, gt[reference.image_id], augment_rng=rng)
                y = labels_for(boxes, gt[reference.image_id], cutoff)
            else:
                boxes, feats = proposal_set(row, aug_gt[row.image_id])
                y = labels_for(boxes, aug_gt[row.image_id], cutoff)
            additions.append((feats,y))
        views = regular+additions
        X = np.vstack([f for f,_ in views])
        y = np.concatenate([a for _,a in views])
        fit_rng = np.random.default_rng(seed + 19)
        sampled = []
        availability = {}
        for i in (0,1):
            ix = np.flatnonzero(y==i)
            if not len(ix):
                raise ValueError(f"{name}: no training proposals for class {i}; review polarity, scale or references")
            availability[str(i)] = int(len(ix))
            sampled.append(fit_rng.choice(ix,n_per_class,replace=len(ix)<n_per_class))
        choose = fit_rng.permutation(np.concatenate(sampled))
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, solver="lbfgs", random_state=seed))
        model.fit(X[choose], y[choose])
        methods[name] = {}
        for row in rec[rec.split.isin(["val","test"])].itertuples(index=False):
            box, features = cache[row.image_id]
            score = model.predict_proba(features)[:,1] if len(box) else np.array([])
            methods[name][row.image_id] = box, score
        scaler, logistic = model.steps[0][1], model.steps[1][1]
        extras[name] = {"scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
                        "class1_coef":logistic.coef_[0].tolist(),"class1_intercept":float(logistic.intercept_[0]),
                        "original_views":len(regular),"extra_views":len(additions),"n_chosen_per_class":n_per_class,
                        "available_proposals":availability,"fitted_features":7}
    return methods, extras


def external_predictions(records, pred_file, coverage_file):
    pred = table(pred_file, ["method","image_id","score",*BOX])
    coverage = table(coverage_file, ["method","image_id"])
    if coverage.empty or coverage.duplicated(["method","image_id"]).any():
        raise ValueError("External coverage requires exactly one method/image entry including blank predictions")
    if coverage.method.str.strip().eq("").any() or not set(pred.method) <= set(coverage.method):
        raise ValueError("Unknown or blank method")
    for k in ["score",*BOX]:
        # Preserve round-trip score precision at validation decision thresholds.
        pred[k] = pred[k].astype("float64")
    if not np.isfinite(pred[["score",*BOX]].to_numpy(float)).all():
        raise ValueError("Nonfinite score or box")
    if ((pred.x_max <= pred.x_min)|(pred.y_max<=pred.y_min)).any():
        raise ValueError("Invalid predicted box")
    wanted = records[records.split.isin(["val","test"])]
    ids = set(wanted.image_id)
    if not set(pred.image_id) <= ids:
        raise ValueError("Predictions include unexpected image IDs")
    models = {}
    for method, cov in coverage.groupby("method"):
        if set(cov.image_id) != ids:
            raise ValueError(f"{method}: score every val/test image including negative images")
        out = {}
        chosen = pred[pred.method.eq(method)]
        for row in wanted.itertuples(index=False):
            frames = chosen[chosen.image_id.eq(row.image_id)]
            _, roi, _, _ = pixels(row)
            box = frames[BOX].to_numpy(float)
            if len(box) and ((box[:,:2]<0).any() or (box[:,2] > roi.shape[1]).any() or
                            (box[:,3] > roi.shape[0]).any()):
                raise ValueError(f"{row.image_id}: export and clip predictions in original-image coordinates")
            center = (box[:,:2]+box[:,2:]-1)/2
            keep = centre_in_roi(center[:,0],center[:,1],roi)
            out[row.image_id] = box[keep], frames.score.to_numpy(float)[keep]
        models[method] = out
    return models


def choose_thresholds(pred, rows, refs, budgets, iou_cut):
    if not sum(len(refs[r.image_id]) for r in rows):
        raise ValueError("Validation requires some labelled pores")
    # Descend every unique cutoff (including ties), updating only films whose
    # candidate set changed. FP is monotone: adding k proposals adds <=k
    # one-to-one matches, so lower thresholds cannot repair an exceeded budget.
    order = []
    sorted_boxes = {}
    ref_boxes = {}
    for row in rows:
        boxes, scores = pred[row.image_id]
        ix = np.argsort(-scores, kind="stable")
        sorted_boxes[row.image_id] = boxes[ix]
        ref_boxes[row.image_id] = refs[row.image_id][BOX].to_numpy(float)
        order.extend((float(scores[k]),row.image_id) for k in ix)
    order.sort(key=lambda item: item[0], reverse=True)
    n = sum(len(ref_boxes[r.image_id]) for r in rows)
    active, matches = defaultdict(int), defaultdict(int)
    total_pred = total_tp = 0
    best = {budget:(0,0,np.inf) for budget in budgets}
    start = 0
    evaluated = 1
    while start < len(order):
        threshold = order[start][0]
        stop = start
        changed = set()
        while stop < len(order) and order[stop][0] == threshold:
            key = order[stop][1]
            active[key] += 1
            changed.add(key)
            stop += 1
        for key in changed:
            new_tp = len(match_boxes(sorted_boxes[key][:active[key]],ref_boxes[key],iou_cut))
            total_tp += new_tp-matches[key]
            matches[key] = new_tp
        total_pred += stop - start
        fp = total_pred-total_tp
        evaluated += 1
        if fp > max(budgets)*len(rows) + 1e-9:
            break
        quality = (total_tp,-fp,threshold)
        for budget in budgets:
            if fp <= budget*len(rows)+1e-9 and quality > best[budget]:
                best[budget] = quality
        start = stop
    results = {}
    for budget,(best_tp,neg_fp,threshold) in best.items():
        best_fp = -neg_fp
        stats = {"val_tp":best_tp,"val_gt":n,"val_fp":best_fp,"val_films":len(rows),
                 "val_fp_per_film":best_fp/len(rows),"unique_cutoffs_visited_across_budgets":evaluated,
                 "operating_status":("no_positive_recall_within_validation_budget" if best_tp==0
                                     else "within_validation_budget")}
        results[budget] = (threshold,stats)
    return results


def choose_threshold(pred, rows, refs, budget, iou_cut):
    return choose_thresholds(pred,rows,refs,[budget],iou_cut)[budget]


def paired_cluster(frame, left, right, reps, seed):
    by = frame.groupby(["method","workpiece_id"])[COUNTS].sum()
    a, b = by.loc[left].sort_index(), by.loc[right].sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Methods must evaluate the identical workpieces")
    rng = np.random.default_rng(seed)
    a, b = a.to_numpy(), b.to_numpy()
    def values(matrix):
        return rates(dict(zip(COUNTS,matrix.sum(axis=0))))
    p, q = values(a), values(b)
    boot = defaultdict(list)
    for _ in range(reps):
        indices = rng.integers(len(a),size=len(a))
        x, y = values(a[indices]), values(b[indices])
        for k in METRICS:
            if x[k] is not None and y[k] is not None:
                boot[k].append(x[k]-y[k])
    out = []
    for k in METRICS:
        ci = np.quantile(boot[k],[.025,.975]).tolist() if len(a)>=2 and boot[k] else [None,None]
        out.append({"method":left,"reference_method":right,"metric":k,
                    "delta":p[k]-q[k] if p[k] is not None and q[k] is not None else None,
                    "lo95":ci[0],"hi95":ci[1],"valid_resamples":len(boot[k]),
                    "requested_resamples":reps,"independent_workpieces":len(a)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Folder with original records and instances CSVs")
    parser.add_argument("--instances",type=Path,help="Alternative CSV for original reference instances with externally assessed strata")
    parser.add_argument("--aug",type=Path,help="Folder with paired generated records and instances")
    parser.add_argument("--predictions",type=Path,help="External detector table, skip training")
    parser.add_argument("--prediction-coverage",type=Path,help="All method/image_id pairs including empty outputs")
    parser.add_argument("--weak-cnr-max",type=float,help="Optional locked cutoff using instances.csv cnr; default uses independent weak flags")
    parser.add_argument("--reference-method",help="External baseline method (default alphabetically first)")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fp-budget",type=float,default=1.)
    parser.add_argument("--froc-budgets",type=float,nargs="+",default=[.25,.5,1.,2.],help="Additional validation-only FP/film budgets for test readout")
    parser.add_argument("--iou",type=float,default=.15,help="Low-overlap tolerance for small boxes; lock before testing")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--bootstrap",type=int,default=500)
    parser.add_argument("--per-class",type=int,default=2500)
    args=parser.parse_args()
    if args.out.exists() or not (0<args.iou<=1) or not np.isfinite(args.fp_budget) or args.fp_budget<0 or args.bootstrap<0 or args.per_class<1:
        parser.error("Require a new output path, 0 < --iou <= 1, a nonnegative finite budget / resamples and positive fit size")
    budgets = sorted(set(args.froc_budgets+[args.fp_budget]))
    if not np.isfinite(budgets).all() or min(budgets)<0:
        parser.error("FROC budgets must be finite and nonnegative")
    if bool(args.predictions)==bool(args.aug) or bool(args.predictions)!=bool(args.prediction_coverage):
        parser.error("Choose --aug or the pair --predictions and --prediction-coverage")
    rec, gt = load_data(args.data, instances=args.instances)
    validate_original(rec)
    excluded = prepare_references(rec,gt)
    if args.weak_cnr_max is not None:
        if not np.isfinite(args.weak_cnr_max) or args.weak_cnr_max<0:
            parser.error("Invalid weak CNR cutoff")
        for ref in gt.values():
            v = pd.to_numeric(ref["cnr"].replace("",np.nan),errors="raise").to_numpy(float)
            if np.isinf(v).any() or (v<0).any():
                raise ValueError("--weak-cnr-max requires a nonnegative, consistently measured CNR for every observed original instance")
            ref["weak"] = pd.array([val <= args.weak_cnr_max if np.isfinite(val) else pd.NA for val in v], dtype="boolean")
    if args.predictions:
        # Validate the reference coordinates in every evaluated assessment mask.
        for row in rec[rec.split.isin(["val","test"])].itertuples(index=False):
            _,roi,_,_ = pixels(row)
            ref=gt[row.image_id]
            if len(ref) and not centre_in_roi(ref.cx_px,ref.cy_px,roi).all():
                raise ValueError(f"{row.image_id}: an annotated centre is outside ROI")
        methods = external_predictions(rec,args.predictions,args.prediction_coverage)
        fit = {}
        reference = args.reference_method or sorted(methods)[0]
    else:
        aug, aug_gt = load_data(args.aug)
        check_pairs(rec,aug,aug_gt)
        methods,fit=train_detectors(rec,aug,gt,aug_gt,args.iou,args.per_class,args.seed)
        reference=MODEL_ARMS[0]
    if reference not in methods:
        raise ValueError("Unknown reference method")
    per_film, summary, pred_rows, coverage = [],{},[],[]
    per_group, per_instance, froc = [], [], []
    val = list(rec[rec.split.eq("val")].itertuples(index=False))
    test = list(rec[rec.split.eq("test")].itertuples(index=False))
    for name,pred in methods.items():
        points=choose_thresholds(pred,val,gt,budgets,args.iou)
        thr, op=points[args.fp_budget]
        for budget in budgets:
            level, validation = points[budget]
            total = dict.fromkeys(COUNTS,0)
            for r in test:
                box, score = pred[r.image_id]
                stats = count_image(box[score>=level],gt[r.image_id],args.iou,include_groups=False)
                for k in COUNTS:
                    total[k] += stats[k]
            summary_at_point = rates(total)
            froc.append({"method":name,"validation_budget":budget,
                         "threshold":level if np.isfinite(level) else None,
                         "val_fp_per_film":validation["val_fp_per_film"],
                         "test_fp_per_film":summary_at_point["fp_per_film"],
                         "test_recall":summary_at_point["recall"],"test_weak_recall":summary_at_point["weak_recall"],
                         "test_gt":total["gt"],"test_weak_gt":total["weak_gt"],"test_films":total["films"]})
        for r in val+test:
            box,score=pred[r.image_id]
            coverage.append({"method":name,"image_id":r.image_id})
            for b,s in zip(box,score):
                pred_rows.append(dict(method=name,image_id=r.image_id,score=float(s),**dict(zip(BOX,b))))
        for r in test:
            box,score=pred[r.image_id]
            groups, instances = [], []
            row=count_image(box[score>=thr],gt[r.image_id],args.iou,
                            group_detail=groups,instance_detail=instances)
            ids = {"method":name,"image_id":r.image_id,"film_id":r.film_id,"workpiece_id":r.workpiece_id}
            per_group.extend({**ids,**result} for result in groups)
            per_instance.extend({**ids,**result} for result in instances)
            per_film.append(dict(method=name,image_id=r.image_id,film_id=r.film_id,workpiece_id=r.workpiece_id,**row))
        counts={k:sum(x[k] for x in per_film if x["method"]==name) for k in COUNTS}
        summary[name]={"threshold":float(thr) if np.isfinite(thr) else None,
                       "threshold_rule":"score >= threshold; null threshold means no alarms",
                       **op,"test_counts":counts,"test_rates":rates(counts)}
    frame=pd.DataFrame(per_film)
    deltas=[]
    for name in methods:
        for baseline in dict.fromkeys([reference, "real_paste"] if name=="real_physics" and "real_paste" in methods else [reference]):
            if name != baseline:
                deltas.extend(paired_cluster(frame,name,baseline,args.bootstrap,args.seed))
    from tempfile import TemporaryDirectory
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out=Path(tmp)/"result"
        out.mkdir()
        frame.to_csv(out/"per_film.csv",index=False)
        pd.DataFrame(froc).to_csv(out/"froc.csv",index=False)
        ids = ["method","image_id","film_id","workpiece_id"]
        pd.DataFrame(per_group,columns=ids+["cluster_id","n_ref","n_local_calls","n_matched",
                     "count_error_signed","under_count","merge_proxy"]).to_csv(out/"per_group.csv",index=False)
        pd.DataFrame(per_instance,columns=ids+["instance_id","cluster_id","weak","hit","matched_x_min",
                     "matched_y_min","matched_x_max","matched_y_max"]).to_csv(out/"per_instance.csv",index=False)
        pd.DataFrame(deltas,columns=["method","reference_method","metric","delta","lo95","hi95",
                     "valid_resamples","requested_resamples","independent_workpieces"]).to_csv(out/"paired_differences.csv",index=False)
        pd.DataFrame(pred_rows,columns=["method","image_id","score",*BOX]).to_csv(out/"predictions.csv",index=False)
        pd.DataFrame(coverage).to_csv(out/"prediction_coverage.csv",index=False)
        sources = {"original_records":args.data/"records.csv",
                   "original_instances":args.instances or args.data/"instances.csv"}
        if args.aug:
            sources.update(generated_records=args.aug/"records.csv",generated_instances=args.aug/"instances.csv")
        else:
            sources.update(predictions=args.predictions,prediction_coverage=args.prediction_coverage)
        hashes = {k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()}
        protocol={"source_table_sha256":hashes,"domain":rec.domain.iloc[0],"test_subset":"original","excluded_outside_train_roi":excluded,"iou":args.iou,"fp_budget_validation":args.fp_budget,
                  "weak_definition":(f"cnr <= {args.weak_cnr_max}" if args.weak_cnr_max is not None else "prespecified instances.csv weak flag"),
                  "seed":args.seed,"bootstrap":args.bootstrap,"fit":fit,"models":summary}
        (out/"metrics.json").write_text(json.dumps(protocol,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        out.rename(args.out)
    for name,entry in summary.items():
        print(name, entry["test_counts"],entry["test_rates"])


if __name__=="__main__":
    main()
